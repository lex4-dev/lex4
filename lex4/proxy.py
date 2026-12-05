#!/usr/bin/env python3
"""Lex4 Smart OpenAI-compatible HTTP proxy (:8888 -> 127.0.0.1:8000).

Features (stdlib-only, 100% compatible with DFlash2 speculative decoding and Blackwell CUDA graphs):
  1. Live per-request Quality <-> Speed <-> NVMe mode dial (`fast` / `balanced` / `exact`):
       - Smart auto-routing (`LEX4_AUTO_MODE=true`): sends context compressions, quick logs,
         greetings, and short casual Q&A to `fast` (0 GB NVMe, ~0.36s TTFT) while keeping coding,
         math, long prompts, high-effort, and large tool outputs on `balanced` (~30-39 tok/s).
       - Chat prefix overrides (`LEX4_PREFIX_COMMANDS=true`): `/fast`, `/balanced`, `/exact`
         (alias `/ultra`), `/deep`, `/max`, `/low` on the last user message always override auto.
       - API parameter: pass `"lex4_mode": "fast"|"balanced"|"exact"` (or `"lexicon_mode"`).
  2. Default GLM-5.3-Flash thinking settings when caller did not specify them:
       - `chat_template_kwargs.reasoning_effort = "low"`
       - `chat_template_kwargs.clear_thinking   = False` (multi-turn KV prefix cache reuse)
  3. Optional model aliasing (`LEX4_MODEL_ALIASES`, default empty).
  4. Runaway-thinking budget (`LEX4_MAX_THINKING_TOKENS`, default 512; 0=off; or per-request
     `lex4_max_thinking_tokens`): zero overhead when `</think>` closes naturally before cap.
  5. Live telemetry: `GET /lex4/stats` (alias `/lexicon/stats`) and `X-Lex4-Mode` response headers.
"""
from __future__ import annotations

import copy
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import signal
import sys
import threading
import time

HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
})

PREFIX_CMD_RE = re.compile(
    r"^\s*/(fast|balanced|exact|ultra|deep|max|low)[ \t\r\n]+(.+)$",
    re.DOTALL | re.IGNORECASE,
)
CLOSING_THINK_TEXT = "\n\nI have enough to write the final answer clearly and concisely.\n"
LEXICON_MODE_ALIASES = {
    "fast": "fast",
    "speed": "fast",
    "turbo": "fast",
    "balanced": "balanced",
    "default": "balanced",
    "auto": "balanced",
    "normal": "balanced",
    "exact": "exact",
    "ultra": "exact",
    "quality": "exact",
    "full": "exact",
    "lossless": "exact",
    "100": "exact",
}

_HARD_PROMPT_RE = re.compile(
    r"(?:```|\\boxed|\b(?:prove|proof|theorem|lemma|equation|integral|derivative|polynomial|"
    r"remainder|modulo|probability|combinatorics|recurrence|algorithm|complexity|implement|"
    r"refactor|debug|traceback|stack\s*trace|exception|segfault|optimize|benchmark|architect|"
    r"architecture|design\s+doc|sql\s+query|regex|regular\s+expression|dockerfile|kubernetes|"
    r"write\s+(?:a|me\s+a)\s+(?:python|rust|c\+\+|go|java|typescript|javascript|bash|sql|function|class|script))\b)",
    re.IGNORECASE,
)
_QUICK_ACTION_RE = re.compile(
    r"^\s*(?:hi|hey|hello|yo|good\s+(?:morning|afternoon|evening|night)|gm|gn|thanks|thank\s+you|"
    r"thx|ty|ok|okay|sure|yes|no|yep|nope|got\s+it|sounds\s+good|done|cool|great|awesome|perfect|"
    r"status|ping|test|log|record|add|save|track|note|remind|set\s+a\s+reminder|check|"
    r"what\s+time|what'?s\s+the\s+(?:weather|date|time)|how\s+are\s+you|who\s+are\s+you)\b",
    re.IGNORECASE,
)


def normalize_lexicon_mode(raw: str | None) -> str | None:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    return LEXICON_MODE_ALIASES.get(key)


def _extract_msg_text(msg: dict) -> tuple[str, bool]:
    """Return `(plain_text, has_media)` for a chat message."""
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip(), False
    if isinstance(content, list):
        parts: list[str] = []
        has_media = False
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif itype in ("image_url", "image", "input_audio", "video_url"):
                has_media = True
        return "\n".join(parts).strip(), has_media
    return "", False


def classify_auto_lexicon_mode(
    payload: dict,
    *,
    caller_effort: str | None,
    enable_thinking_false: bool,
) -> tuple[str, str]:
    """Zero-latency conservative auto-router (`fast` vs `balanced`; never forces `exact` unasked).

    Routes provably safe low-effort turns (context compressions, quick diary/assistant logs,
    greetings, short casual Q&A) to `fast` (0 GB NVMe, ~0.36s TTFT) and everything else to
    `balanced` (~30-39 tok/s, warm adaptive paging).
    """
    if enable_thinking_false:
        return "fast", "enable_thinking_false"
    if caller_effort in ("high", "max"):
        return "balanced", "high_effort"

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return "balanced", "no_messages"

    last_msg = messages[-1] if isinstance(messages[-1], dict) else {}
    last_role = last_msg.get("role")
    if last_role == "tool":
        t_txt, t_media = _extract_msg_text(last_msg)
        if t_media or len(t_txt) > 1500:
            return "balanced", "large_tool_result"

    last_user: dict | None = None
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            last_user = m
            break
    if last_user is None:
        return "balanced", "no_user_msg"

    u_txt, has_media = _extract_msg_text(last_user)
    if has_media or not u_txt or len(u_txt) > 140 or _HARD_PROMPT_RE.search(u_txt):
        return "balanced", "complex_or_long"

    if _QUICK_ACTION_RE.search(u_txt):
        return "fast", "quick_action"

    if not payload.get("tools") and len(u_txt) <= 100 and u_txt.count("\n") <= 1:
        return "fast", "short_chat"

    return "balanced", "default"


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw == "":
        return default
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return default


def estimate_thinking_tokens(text: str, chunks: int) -> int:
    """Estimate reasoning tokens without a tokenizer (calibrated to GLM-5.3-Flash ~2.5-3.1 chars/tok)."""
    return max(int(chunks), len(text) // 3)


def _strip_prefix_from_message(msg: dict) -> str | None:
    """If user message content begins with `/fast|deep|max|low <rest>`, strip the prefix in place and return cmd."""
    content = msg.get("content")
    if isinstance(content, str):
        m = PREFIX_CMD_RE.match(content)
        if m and m.group(2).strip():
            msg["content"] = m.group(2)
            return m.group(1).lower()
        return None
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                m = PREFIX_CMD_RE.match(part["text"])
                if m and m.group(2).strip():
                    part["text"] = m.group(2)
                    return m.group(1).lower()
                return None
    return None


def prepare_chat_request(
    path: str,
    body: bytes,
    *,
    default_effort: str | None = "low",
    default_clear_thinking: bool | None = False,
    model_aliases: dict[str, str] | None = None,
    enable_prefix_commands: bool = True,
    default_max_thinking_tokens: int = 0,
    default_lexicon_mode: str | None = None,
    enable_auto_mode: bool = False,
) -> tuple[bytes, bool, dict]:
    """Rewrite chat/completion payloads with aliases, prefix overrides, mode dial, and thinking defaults.

    Returns `(possibly_modified_body, was_modified, meta)` where `meta` has:
      - `is_chat`: bool
      - `payload`: parsed dict (with proxy-only keys stripped) or None
      - `prefix_cmd`: "fast" | "balanced" | "exact" | "ultra" | "deep" | "max" | "low" | None
      - `lexicon_mode`: "fast" | "balanced" | "exact" | None
      - `mode_source`: "prefix" | "api" | "auto:<reason>" | "default" | None
      - `max_thinking_tokens`: effective cap (int >= 0) for this request
      - `client_stream`: bool
    """
    empty_meta = {
        "is_chat": False,
        "payload": None,
        "prefix_cmd": None,
        "lexicon_mode": None,
        "mode_source": None,
        "max_thinking_tokens": 0,
        "client_stream": False,
    }
    clean_path = path.split("?", 1)[0].rstrip("/")
    is_chat = clean_path == "/v1/chat/completions"
    is_comp = clean_path == "/v1/completions"
    if (not is_chat and not is_comp) or not body:
        return body, False, empty_meta
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return body, False, empty_meta
    if not isinstance(payload, dict):
        return body, False, empty_meta

    changed = False
    prefix_cmd: str | None = None
    explicit_cap: int | None = None
    explicit_mode: str | None = None

    if "lex4_mode" in payload:
        raw_mode = payload.pop("lex4_mode")
        changed = True
        explicit_mode = normalize_lexicon_mode(raw_mode)
    if "lexicon_mode" in payload:
        raw_mode = payload.pop("lexicon_mode")
        changed = True
        if explicit_mode is None:
            explicit_mode = normalize_lexicon_mode(raw_mode)

    for cap_key in ("lex4_max_thinking_tokens", "lexicon_max_thinking_tokens"):
        if cap_key in payload:
            raw_cap = payload.pop(cap_key)
            changed = True
            if explicit_cap is None and raw_cap is not None:
                try:
                    explicit_cap = max(0, int(raw_cap))
                except (TypeError, ValueError):
                    explicit_cap = 0

    if model_aliases and isinstance(payload.get("model"), str):
        mapped = model_aliases.get(payload["model"])
        if mapped and mapped != payload["model"]:
            payload["model"] = mapped
            changed = True

    caller_effort: str | None = None
    prefix_mode: str | None = None
    enable_thinking_false = False
    if is_chat:
        raw_ctk = payload.get("chat_template_kwargs")
        if isinstance(raw_ctk, dict) and raw_ctk.get("enable_thinking") is False:
            enable_thinking_false = True
        if isinstance(raw_ctk, dict) and isinstance(raw_ctk.get("reasoning_effort"), str):
            caller_effort = raw_ctk["reasoning_effort"].strip().lower()
        elif isinstance(payload.get("reasoning_effort"), str):
            caller_effort = payload["reasoning_effort"].strip().lower()

        messages = payload.get("messages")
        if (
            enable_prefix_commands
            and isinstance(messages, list)
            and messages
            and not payload.get("continue_final_message")
            and isinstance(messages[-1], dict)
            and messages[-1].get("role") == "user"
        ):
            prefix_cmd = _strip_prefix_from_message(messages[-1])
            if prefix_cmd is not None:
                changed = True
                if prefix_cmd == "fast":
                    messages.append({"role": "assistant", "content": ""})
                    payload["continue_final_message"] = True
                    payload["add_generation_prompt"] = False
                    prefix_mode = "fast"
                elif prefix_cmd == "balanced":
                    prefix_mode = "balanced"
                elif prefix_cmd in ("exact", "ultra"):
                    prefix_mode = "exact"
                    if caller_effort not in ("high", "max"):
                        ctk_p = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
                        ctk_p["reasoning_effort"] = "high"
                        payload["chat_template_kwargs"] = ctk_p
                        payload.pop("reasoning_effort", None)
                        caller_effort = "high"
                elif prefix_cmd in ("deep", "max", "low"):
                    eff = "high" if prefix_cmd == "deep" else prefix_cmd
                    ctk_p = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
                    ctk_p["reasoning_effort"] = eff
                    payload["chat_template_kwargs"] = ctk_p
                    payload.pop("reasoning_effort", None)
                    caller_effort = eff

        if default_effort or default_clear_thinking is not None or isinstance(payload.get("chat_template_kwargs"), dict):
            ctk = payload.get("chat_template_kwargs")
            if ctk is None:
                ctk = {}
            elif isinstance(ctk, dict):
                ctk = dict(ctk)
            else:
                ctk = None
            if ctk is not None:
                ctk_changed = False
                # GLM-5.3's chat_template.jinja ignores `enable_thinking` and defaults to
                # `Reasoning Effort: Max` when `reasoning_effort` is omitted! Translate
                # `enable_thinking=False` (e.g. Hermes context compression) into the clean
                # zero-think prefill lane (`<think></think>`) + `reasoning_effort="low"`.
                if ctk.get("enable_thinking") is False and prefix_cmd is None:
                    if "reasoning_effort" not in ctk and "reasoning_effort" not in payload:
                        ctk["reasoning_effort"] = "low"
                        ctk_changed = True
                    if (
                        not payload.get("continue_final_message")
                        and isinstance(messages, list)
                        and messages
                        and isinstance(messages[-1], dict)
                        and messages[-1].get("role") != "assistant"
                    ):
                        messages.append({"role": "assistant", "content": ""})
                        payload["continue_final_message"] = True
                        payload["add_generation_prompt"] = False
                        changed = True
                has_caller_effort = (
                    "reasoning_effort" in ctk
                    or "reasoning_effort" in payload
                )
                if default_effort and not has_caller_effort:
                    ctk["reasoning_effort"] = default_effort
                    ctk_changed = True
                if default_clear_thinking is not None and "clear_thinking" not in ctk:
                    ctk["clear_thinking"] = bool(default_clear_thinking)
                    ctk_changed = True
                if ctk_changed:
                    payload["chat_template_kwargs"] = ctk
                    changed = True

    existing_xargs = payload.get("vllm_xargs")
    existing_mode = None
    if isinstance(existing_xargs, dict):
        if "lex4_mode" in existing_xargs:
            existing_mode = normalize_lexicon_mode(existing_xargs.get("lex4_mode"))
        elif "lexicon_mode" in existing_xargs:
            existing_mode = normalize_lexicon_mode(existing_xargs.get("lexicon_mode"))
    mode_source: str | None = None
    if prefix_mode is not None:
        resolved_mode = prefix_mode
        mode_source = "prefix"
    elif explicit_mode is not None:
        resolved_mode = explicit_mode
        mode_source = "api"
    elif existing_mode is not None:
        resolved_mode = existing_mode
        mode_source = "api"
    elif enable_auto_mode and is_chat:
        resolved_mode, auto_reason = classify_auto_lexicon_mode(
            payload,
            caller_effort=caller_effort,
            enable_thinking_false=enable_thinking_false,
        )
        mode_source = f"auto:{auto_reason}"
    else:
        resolved_mode = normalize_lexicon_mode(default_lexicon_mode)
        if resolved_mode is not None:
            mode_source = "default"
    if resolved_mode is not None:
        xargs_out = dict(existing_xargs) if isinstance(existing_xargs, dict) else {}
        if xargs_out.get("lexicon_mode") != resolved_mode:
            xargs_out["lexicon_mode"] = resolved_mode
            payload["vllm_xargs"] = xargs_out
            changed = True

    effective_cap = 0
    if is_chat and isinstance(payload.get("messages"), list) and not payload.get("continue_final_message"):
        if explicit_cap is not None:
            effective_cap = explicit_cap
        elif default_max_thinking_tokens > 0:
            if prefix_cmd in ("fast", "exact", "ultra", "deep", "max"):
                effective_cap = 0
            elif caller_effort in ("high", "max"):
                effective_cap = 0
            else:
                effective_cap = int(default_max_thinking_tokens)

    meta = {
        "is_chat": is_chat,
        "payload": payload,
        "prefix_cmd": prefix_cmd,
        "lexicon_mode": resolved_mode,
        "mode_source": mode_source,
        "max_thinking_tokens": effective_cap,
        "client_stream": bool(payload.get("stream")),
    }
    if not changed:
        return body, False, meta
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), True, meta


def maybe_inject_defaults(
    path: str,
    body: bytes,
    *,
    default_effort: str | None = "low",
    default_clear_thinking: bool | None = False,
    model_aliases: dict[str, str] | None = None,
    enable_prefix_commands: bool = True,
) -> tuple[bytes, bool]:
    """Inject default chat_template_kwargs (on /v1/chat/completions) and apply model_aliases (on chat/completions).

    Returns (possibly_modified_body, was_modified). Never raises on malformed/non-JSON payloads.
    """
    out, changed, _ = prepare_chat_request(
        path,
        body,
        default_effort=default_effort,
        default_clear_thinking=default_clear_thinking,
        model_aliases=model_aliases,
        enable_prefix_commands=enable_prefix_commands,
        default_max_thinking_tokens=0,
    )
    return out, changed


def build_continuation_payload(orig_payload: dict, captured_reasoning: str, est_think_tokens: int) -> dict:
    """Build leg-2 chat payload closing `</think>` after `captured_reasoning` to continue with KV prefix cache."""
    cont = copy.deepcopy(orig_payload)
    msgs = list(cont.get("messages") or [])
    msgs.append({
        "role": "assistant",
        "reasoning_content": captured_reasoning + CLOSING_THINK_TEXT,
        "content": "",
    })
    cont["messages"] = msgs
    cont["continue_final_message"] = True
    cont["add_generation_prompt"] = False
    for key in ("max_tokens", "max_completion_tokens"):
        if isinstance(cont.get(key), int) and cont[key] > 0:
            orig_max = int(cont[key])
            floor_toks = min(256, orig_max)
            cont[key] = max(floor_toks, orig_max - int(est_think_tokens))
    return cont


def maybe_augment_models(body: bytes, model_aliases: dict[str, str] | None) -> bytes:
    """Include configured model aliases in GET /v1/models JSON output so clients validating model ids succeed."""
    if not model_aliases or not body:
        return body
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return body
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return body
    by_id = {item.get("id"): item for item in data["data"] if isinstance(item, dict) and item.get("id")}
    added = False
    for alias, target in model_aliases.items():
        if alias not in by_id and target in by_id:
            clone = dict(by_id[target])
            clone["id"] = alias
            data["data"].append(clone)
            by_id[alias] = clone
            added = True
    if not added:
        return body
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def parse_model_aliases(raw: str | None) -> dict[str, str]:
    """Parse 'alias1=target1,alias2=target2' into {alias: target}."""
    out: dict[str, str] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if "=" in item:
            k, v = item.split("=", 1)
            k, v = k.strip(), v.strip()
            if k and v:
                out[k] = v
    return out


def _read_chunked(rfile) -> bytes:
    parts: list[bytes] = []
    while True:
        line = rfile.readline()
        if not line:
            break
        size_hex = line.split(b";", 1)[0].strip()
        if not size_hex:
            continue
        size = int(size_hex, 16)
        if size == 0:
            while True:
                trailer = rfile.readline()
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        parts.append(rfile.read(size))
        rfile.read(2)  # trailing CRLF
    return b"".join(parts)


class LexiconProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address,
        target_host: str,
        target_port: int,
        *,
        default_effort: str | None = "low",
        default_clear_thinking: bool | None = False,
        model_aliases: dict[str, str] | None = None,
        enable_prefix_commands: bool = True,
        default_max_thinking_tokens: int = 0,
        default_lexicon_mode: str | None = None,
        enable_auto_mode: bool = True,
        timeout: float = 1800.0,
    ):
        self.target_host = target_host
        self.target_port = int(target_port)
        self.default_effort = (default_effort or "").strip() or None
        self.default_clear_thinking = default_clear_thinking
        self.model_aliases = dict(model_aliases or {})
        self.enable_prefix_commands = bool(enable_prefix_commands)
        self.default_max_thinking_tokens = max(0, int(default_max_thinking_tokens))
        self.default_lexicon_mode = normalize_lexicon_mode(default_lexicon_mode)
        self.enable_auto_mode = bool(enable_auto_mode)
        self.upstream_timeout = float(timeout)
        self._stats_lock = threading.Lock()
        self._mode_counts: dict[str, int] = {"fast": 0, "balanced": 0, "exact": 0, "other": 0}
        self._source_counts: dict[str, int] = {}
        super().__init__(server_address, LexiconProxyHandler)

    def record_mode(self, mode: str | None, source: str | None) -> None:
        with self._stats_lock:
            k = mode if mode in self._mode_counts else "other"
            self._mode_counts[k] += 1
            if source:
                self._source_counts[source] = self._source_counts.get(source, 0) + 1

    def stats_snapshot(self) -> dict:
        with self._stats_lock:
            return {
                "auto_mode": self.enable_auto_mode,
                "default_effort": self.default_effort,
                "default_lexicon_mode": self.default_lexicon_mode or "server-default",
                "modes": dict(self._mode_counts),
                "sources": dict(self._source_counts),
                "total_chat_requests": sum(self._mode_counts.values()),
            }


class LexiconProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return  # stay quiet on normal traffic; errors print explicitly

    def _read_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            return _read_chunked(self.rfile)
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        length = int(raw_len)
        return self.rfile.read(length) if length > 0 else b""

    def _send_chunk(self, data: bytes) -> None:
        if not data:
            return
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _build_upstream_headers(self, body_len: int) -> dict[str, str]:
        srv: LexiconProxyServer = self.server  # type: ignore[assignment]
        out_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in HOP_BY_HOP or kl in ("host", "content-length"):
                continue
            out_headers[k] = v
        out_headers["Host"] = f"{srv.target_host}:{srv.target_port}"
        if body_len or self.command in ("POST", "PUT", "PATCH"):
            out_headers["Content-Length"] = str(body_len)
        out_headers["Connection"] = "close"
        return out_headers

    def _forward_with_thinking_cap(
        self, payload: dict, cap: int, client_stream: bool, meta: dict | None = None
    ) -> None:
        """Handle POST /v1/chat/completions with a runaway-thinking budget cap (`cap > 0`)."""
        srv: LexiconProxyServer = self.server  # type: ignore[assignment]
        leg1_payload = copy.deepcopy(payload)
        leg1_payload["stream"] = True
        if not client_stream:
            leg1_payload["stream_options"] = {"include_usage": True}
        leg1_body = json.dumps(leg1_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        leg1_headers = self._build_upstream_headers(len(leg1_body))

        conn1 = http.client.HTTPConnection(srv.target_host, srv.target_port, timeout=srv.upstream_timeout)
        headers_sent = False
        try:
            conn1.request("POST", self.path, body=leg1_body, headers=leg1_headers)
            resp1 = conn1.getresponse()
            if resp1.status != 200:
                err_body = resp1.read()
                print(
                    f"[lex4-proxy] upstream {resp1.status} on {self.command} {self.path}: "
                    f"{err_body.decode('utf-8', 'replace')[:400]}",
                    flush=True,
                )
                self.send_response(resp1.status, resp1.reason)
                for k, v in resp1.getheaders():
                    kl = k.lower()
                    if kl in HOP_BY_HOP or kl == "content-length":
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(err_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_body)
                self.wfile.flush()
                self.close_connection = True
                return

            if client_stream:
                self.send_response(200, "OK")
                for k, v in resp1.getheaders():
                    kl = k.lower()
                    if kl in HOP_BY_HOP or kl == "content-length":
                        continue
                    self.send_header(k, v)
                if meta is not None and meta.get("lexicon_mode"):
                    self.send_header("X-Lex4-Mode", str(meta["lexicon_mode"]))
                    self.send_header("X-Lexicon-Mode", str(meta["lexicon_mode"]))
                    if meta.get("mode_source"):
                        self.send_header("X-Lex4-Mode-Source", str(meta["mode_source"]))
                        self.send_header("X-Lexicon-Mode-Source", str(meta["mode_source"]))
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True

            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            tool_calls_by_idx: dict[int, dict] = {}
            reasoning_chunks = 0
            saw_answer = False
            hit_cap = False
            est_think = 0
            finish_reason = None
            usage = None
            meta_id = f"chatcmpl-lexicon-{int(time.time())}"
            meta_model = str(payload.get("model") or "")
            meta_created = int(time.time())
            reasoning_key = "reasoning_content"

            for raw_line in resp1:
                text_line = raw_line.decode("utf-8", "replace")
                stripped = text_line.strip()
                if not stripped.startswith("data:"):
                    if client_stream:
                        self._send_chunk(raw_line)
                    continue
                data_str = stripped[5:].strip()
                if data_str == "[DONE]":
                    if client_stream:
                        self._send_chunk(b"data: [DONE]\n\n")
                    break
                try:
                    ev = json.loads(data_str)
                except ValueError:
                    if client_stream:
                        self._send_chunk(raw_line)
                    continue

                if ev.get("id"):
                    meta_id = ev["id"]
                if ev.get("model"):
                    meta_model = ev["model"]
                if ev.get("created"):
                    meta_created = ev["created"]
                if ev.get("usage"):
                    usage = ev["usage"]

                for ch in ev.get("choices") or ():
                    delta = ch.get("delta") or {}
                    c_txt = delta.get("content")
                    if c_txt:
                        saw_answer = True
                        content_parts.append(c_txt)
                    tcs = delta.get("tool_calls")
                    if tcs:
                        saw_answer = True
                        for tc in tcs:
                            idx = int(tc.get("index", 0))
                            acc = tool_calls_by_idx.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc.get("id"):
                                acc["id"] = tc["id"]
                            if tc.get("type"):
                                acc["type"] = tc["type"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                acc["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                acc["function"]["arguments"] += fn["arguments"]
                    if delta.get("reasoning") and not delta.get("reasoning_content"):
                        reasoning_key = "reasoning"
                    r_txt = delta.get("reasoning_content") or delta.get("reasoning")
                    if r_txt:
                        reasoning_parts.append(r_txt)
                        reasoning_chunks += 1
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]

                if client_stream:
                    self._send_chunk(raw_line)

                if not saw_answer and reasoning_chunks > 0:
                    est_think = estimate_thinking_tokens("".join(reasoning_parts), reasoning_chunks)
                    if est_think >= cap:
                        hit_cap = True
                        # Terminate leg-1's final `data: ...\n` SSE event with its blank line before
                        # injecting close_ev or leg-2 chunks (otherwise W3C SSE parsers concatenate
                        # consecutive `data:` lines into invalid JSON).
                        if client_stream:
                            self._send_chunk(b"\n")
                        break
        finally:
            conn1.close()

        if hit_cap:
            captured_reasoning = "".join(reasoning_parts)
            reasoning_parts.append(CLOSING_THINK_TEXT)
            if client_stream:
                close_ev = {
                    "id": meta_id,
                    "object": "chat.completion.chunk",
                    "created": meta_created,
                    "model": meta_model,
                    "choices": [{"index": 0, "delta": {reasoning_key: CLOSING_THINK_TEXT}, "finish_reason": None}],
                }
                self._send_chunk(f"data: {json.dumps(close_ev, separators=(',', ':'))}\n\n".encode("utf-8"))

            cont_payload = build_continuation_payload(payload, captured_reasoning, est_think)
            cont_payload["stream"] = True
            if not client_stream:
                cont_payload["stream_options"] = {"include_usage": True}
            cont_body = json.dumps(cont_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            cont_headers = self._build_upstream_headers(len(cont_body))

            conn2 = http.client.HTTPConnection(srv.target_host, srv.target_port, timeout=srv.upstream_timeout)
            try:
                conn2.request("POST", self.path, body=cont_body, headers=cont_headers)
                resp2 = conn2.getresponse()
                if resp2.status != 200:
                    if client_stream:
                        self._send_chunk(b"data: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    err_body = resp2.read()
                    self.send_response(resp2.status, resp2.reason)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_body)
                    self.wfile.flush()
                    self.close_connection = True
                    return

                finish_reason = None
                for raw_line in resp2:
                    text_line = raw_line.decode("utf-8", "replace")
                    stripped = text_line.strip()
                    if not stripped.startswith("data:"):
                        if client_stream:
                            self._send_chunk(raw_line)
                        continue
                    data_str = stripped[5:].strip()
                    if data_str == "[DONE]":
                        if client_stream:
                            self._send_chunk(b"data: [DONE]\n\n")
                        break
                    try:
                        ev = json.loads(data_str)
                    except ValueError:
                        if client_stream:
                            self._send_chunk(raw_line)
                        continue

                    # Account honestly for leg-1 thinking tokens inside final usage block
                    if isinstance(ev.get("usage"), dict):
                        u2 = dict(ev["usage"])
                        comp2 = int(u2.get("completion_tokens") or 0)
                        prompt2 = int(u2.get("prompt_tokens") or 0)
                        u2["prompt_tokens"] = max(0, prompt2 - est_think)
                        u2["completion_tokens"] = comp2 + est_think
                        u2["total_tokens"] = u2["prompt_tokens"] + u2["completion_tokens"]
                        ev["usage"] = u2
                        usage = u2
                        raw_line = f"data: {json.dumps(ev, separators=(',', ':'), ensure_ascii=False)}\n\n".encode("utf-8")

                    for ch in ev.get("choices") or ():
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                        if delta.get("tool_calls"):
                            for tc in delta["tool_calls"]:
                                idx = int(tc.get("index", 0))
                                acc = tool_calls_by_idx.setdefault(
                                    idx,
                                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                                )
                                if tc.get("id"):
                                    acc["id"] = tc["id"]
                                if tc.get("type"):
                                    acc["type"] = tc["type"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    acc["function"]["name"] += fn["name"]
                                if fn.get("arguments"):
                                    acc["function"]["arguments"] += fn["arguments"]
                        if ch.get("finish_reason"):
                            finish_reason = ch["finish_reason"]

                    if client_stream:
                        self._send_chunk(raw_line)
            finally:
                conn2.close()

        if client_stream:
            if headers_sent:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            self.close_connection = True
            return

        message: dict = {"role": "assistant", "content": "".join(content_parts)}
        full_reasoning = "".join(reasoning_parts)
        if full_reasoning:
            message["reasoning_content"] = full_reasoning
        if tool_calls_by_idx:
            message["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
        out_obj: dict = {
            "id": meta_id,
            "object": "chat.completion",
            "created": meta_created,
            "model": meta_model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or "stop"}],
        }
        if usage is not None:
            out_obj["usage"] = usage
        out_bytes = json.dumps(out_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.send_response(200, "OK")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out_bytes)))
        if meta is not None and meta.get("lexicon_mode"):
            self.send_header("X-Lex4-Mode", str(meta["lexicon_mode"]))
            self.send_header("X-Lexicon-Mode", str(meta["lexicon_mode"]))
            if meta.get("mode_source"):
                self.send_header("X-Lex4-Mode-Source", str(meta["mode_source"]))
                self.send_header("X-Lexicon-Mode-Source", str(meta["mode_source"]))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(out_bytes)
        self.wfile.flush()
        self.close_connection = True

    def _forward(self) -> None:
        srv: LexiconProxyServer = self.server  # type: ignore[assignment]
        clean_path = self.path.split("?", 1)[0].rstrip("/")
        if self.command == "GET" and clean_path in ("/lex4/stats", "/lexicon/stats"):
            out_bytes = json.dumps(srv.stats_snapshot(), separators=(",", ":")).encode("utf-8")
            self.send_response(200, "OK")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out_bytes)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(out_bytes)
            self.wfile.flush()
            self.close_connection = True
            return

        body = self._read_body()
        meta = None
        if self.command == "POST":
            body, _, meta = prepare_chat_request(
                self.path,
                body,
                default_effort=srv.default_effort,
                default_clear_thinking=srv.default_clear_thinking,
                model_aliases=srv.model_aliases,
                enable_prefix_commands=srv.enable_prefix_commands,
                default_max_thinking_tokens=srv.default_max_thinking_tokens,
                default_lexicon_mode=srv.default_lexicon_mode,
                enable_auto_mode=srv.enable_auto_mode,
            )
            if meta is not None and meta.get("is_chat"):
                srv.record_mode(meta.get("lexicon_mode"), meta.get("mode_source"))

        if (
            self.command == "POST"
            and meta is not None
            and meta["is_chat"]
            and meta["payload"] is not None
            and meta["max_thinking_tokens"] > 0
        ):
            try:
                self._forward_with_thinking_cap(
                    meta["payload"], meta["max_thinking_tokens"], meta["client_stream"], meta=meta
                )
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except OSError as exc:
                self._send_502(exc)
            return

        out_headers = self._build_upstream_headers(len(body))
        conn = http.client.HTTPConnection(srv.target_host, srv.target_port, timeout=srv.upstream_timeout)
        try:
            conn.request(self.command, self.path, body=body if body else None, headers=out_headers)
            resp = conn.getresponse()

            clean_path = self.path.split("?", 1)[0].rstrip("/")
            if self.command == "GET" and clean_path == "/v1/models" and resp.status == 200 and srv.model_aliases:
                raw_resp = resp.read()
                aug = maybe_augment_models(raw_resp, srv.model_aliases)
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    kl = k.lower()
                    if kl in HOP_BY_HOP or kl == "content-length":
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(aug)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(aug)
                self.wfile.flush()
                self.close_connection = True
                return

            resp_headers: list[tuple[str, str]] = []
            is_chunked = False
            has_content_length = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl == "transfer-encoding" and "chunked" in v.lower():
                    is_chunked = True
                    continue
                if kl in HOP_BY_HOP:
                    continue
                if kl == "content-length":
                    has_content_length = True
                resp_headers.append((k, v))

            if resp.status >= 400:
                err_body = resp.read()
                print(
                    f"[lex4-proxy] upstream {resp.status} on {self.command} {self.path}: "
                    f"{err_body.decode('utf-8', 'replace')[:400]}",
                    flush=True,
                )
                self.send_response(resp.status, resp.reason)
                for k, v in resp_headers:
                    if k.lower() == "content-length":
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(err_body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err_body)
                self.wfile.flush()
                self.close_connection = True
                return

            # Stream chunked or unknown-length responses immediately via HTTP/1.1 chunked framing.
            use_chunked_out = is_chunked or (not has_content_length and resp.status not in (204, 304))
            self.send_response(resp.status, resp.reason)
            for k, v in resp_headers:
                self.send_header(k, v)
            if meta is not None and meta.get("lexicon_mode"):
                self.send_header("X-Lex4-Mode", str(meta["lexicon_mode"]))
                self.send_header("X-Lexicon-Mode", str(meta["lexicon_mode"]))
                if meta.get("mode_source"):
                    self.send_header("X-Lex4-Mode-Source", str(meta["mode_source"]))
                    self.send_header("X-Lexicon-Mode-Source", str(meta["mode_source"]))
            if use_chunked_out:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

            if use_chunked_out:
                while True:
                    chunk = resp.read1(16384)
                    if not chunk:
                        break
                    self._send_chunk(chunk)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except OSError as exc:
            self._send_502(exc)
        finally:
            conn.close()

    def _send_502(self, exc: OSError) -> None:
        msg = json.dumps({"error": {"message": f"lexicon_proxy upstream error: {exc}"}}).encode("utf-8")
        try:
            self.send_response(502, "Bad Gateway")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg)
            self.wfile.flush()
        except OSError:
            pass
        self.close_connection = True

    do_GET = _forward
    do_POST = _forward
    do_PUT = _forward
    do_PATCH = _forward
    do_DELETE = _forward
    do_HEAD = _forward
    do_OPTIONS = _forward


def _env(primary: str, legacy: str, default: str = "") -> str:
    val = os.environ.get(primary)
    if val is not None:
        return val
    val = os.environ.get(legacy)
    if val is not None:
        return val
    return default


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    pid_file = args[0] if args else _env("LEX4_PROXY_PID", "LEXICON_PROXY_PID", "")
    listen_host = _env("LEX4_PROXY_HOST", "LEXICON_PROXY_HOST", "0.0.0.0")
    listen_port = int(_env("LEX4_PROXY_PORT", "LEXICON_PROXY_PORT", "8888"))
    target = _env("LEX4_PROXY_TARGET", "LEXICON_PROXY_TARGET", "127.0.0.1:8000")
    t_host, t_port = target.rsplit(":", 1)
    effort = _env("LEX4_DEFAULT_REASONING_EFFORT", "LEXICON_DEFAULT_REASONING_EFFORT", "low").strip()
    clear_raw = _env("LEX4_DEFAULT_CLEAR_THINKING", "LEXICON_DEFAULT_CLEAR_THINKING", "false").strip()
    clear_val = None if clear_raw == "" else _parse_bool(clear_raw, False)
    aliases = parse_model_aliases(_env("LEX4_MODEL_ALIASES", "LEXICON_MODEL_ALIASES", ""))
    prefix_cmds = _parse_bool(_env("LEX4_PREFIX_COMMANDS", "LEXICON_PREFIX_COMMANDS", "true"), True)
    max_think = _parse_int(_env("LEX4_MAX_THINKING_TOKENS", "LEXICON_MAX_THINKING_TOKENS", "512"), 512)
    default_mode = normalize_lexicon_mode(_env("LEX4_DEFAULT_MODE", "LEXICON_DEFAULT_MODE", ""))
    auto_mode = _parse_bool(_env("LEX4_AUTO_MODE", "LEXICON_AUTO_MODE", "true"), True)

    if pid_file:
        os.makedirs(os.path.dirname(os.path.abspath(pid_file)), exist_ok=True)
        with open(pid_file, "w") as fh:
            fh.write(f"{os.getpid()}\n")

    server = LexiconProxyServer(
        (listen_host, listen_port),
        t_host,
        int(t_port),
        default_effort=effort or None,
        default_clear_thinking=clear_val,
        model_aliases=aliases,
        enable_prefix_commands=prefix_cmds,
        default_max_thinking_tokens=max_think,
        default_lexicon_mode=default_mode,
        enable_auto_mode=auto_mode,
    )

    def _shutdown(signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    print(
        f"[lex4-proxy] listening {listen_host}:{listen_port} -> {t_host}:{t_port} "
        f"(reasoning_effort={effort or 'off'}, clear_thinking={clear_val}, "
        f"mode={default_mode or 'server-default'}, auto_mode={auto_mode}, "
        f"prefix_cmds={prefix_cmds}, max_think={max_think}, aliases={aliases}, pid={os.getpid()})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
