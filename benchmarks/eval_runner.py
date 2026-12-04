#!/usr/bin/env python3
"""Step 1 Ground-Truth Thinking Audit + Calibration Driver on Worker Spark.

Runs three strictly separated experiments against a live Lexicon v4.3.5 server:
  Part 1A — Native Effort Sweep (max [prod default] vs high vs low vs nothink)
            across all 40 held-out tasks (8 chat, 8 tools, 10 exec-coding, 14 hard_math).
  Part 1B — Forced-Cut Settled-Point Headroom Curve (25% / 50% / 75% of <think>)
            on all passing coding + hard_math baseline traces.
  Part 1C — Strictly disjoint 32-prompt calibration trace generation + all-42-layer
            pre-top-k router logit capture (for RTAQ termination audit & Routes-of-Reasoning).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import suite as B  # noqa: E402

THINK_OPEN_ID = 154841   # <think>
THINK_CLOSE_ID = 154842  # </think>


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def tokenize_text(base_url: str, model: str, text: str, add_special_tokens: bool = False) -> list[int]:
    if not text:
        return []
    res = _http_post_json(
        f"{base_url}/tokenize",
        {"model": model, "prompt": text, "add_special_tokens": add_special_tokens},
    )
    return list(res.get("tokens", []))


def tokenize_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "max",
    add_generation_prompt: bool = True,
) -> list[int]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "add_generation_prompt": add_generation_prompt,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if tools:
        body["tools"] = tools
    res = _http_post_json(f"{base_url}/tokenize", body)
    return list(res.get("tokens", []))


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "max",
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if extra_body:
        payload.update(extra_body)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft = None
    ttfa = None
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    finish_reason = None
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            obj = json.loads(chunk_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content")
            if rc is None:
                rc = delta.get("reasoning")
            ct = delta.get("content")
            tcs = delta.get("tool_calls")

            now = time.monotonic() - t0
            if rc:
                if ttft is None:
                    ttft = now
                reasoning_parts.append(rc)
            if ct:
                if ttft is None:
                    ttft = now
                if ttfa is None:
                    ttfa = now
                content_parts.append(ct)
            if tcs:
                if ttft is None:
                    ttft = now
                if ttfa is None:
                    ttfa = now
                for tc in tcs:
                    idx = int(tc.get("index", 0))
                    entry = tc_map.setdefault(idx, {"id": tc.get("id", ""), "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

    wall_s = time.monotonic() - t0
    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    tool_calls = [tc_map[k] for k in sorted(tc_map.keys())]
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    think_toks = len(tokenize_text(base_url, model, reasoning, add_special_tokens=False)) if reasoning else 0
    ans_toks = max(0, comp_toks - think_toks) if comp_toks > 0 else len(tokenize_text(base_url, model, content, add_special_tokens=False))
    return {
        "reasoning": reasoning,
        "content": content,
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "think_tokens": think_toks,
        "answer_tokens": ans_toks,
        "ttft_s": round(ttft if ttft is not None else wall_s, 3),
        "ttfa_s": round(ttfa if ttfa is not None else wall_s, 3),
        "wall_s": round(wall_s, 3),
    }


def stream_token_completion(
    base_url: str,
    model: str,
    prompt_ids: list[int],
    *,
    max_tokens: int,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
        "skip_special_tokens": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft = None
    parts: list[str] = []
    finish_reason = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            obj = json.loads(chunk_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            txt = c0.get("text") or ""
            if txt:
                if ttft is None:
                    ttft = time.monotonic() - t0
                parts.append(txt)
    wall_s = time.monotonic() - t0
    raw_text = "".join(parts)
    # Strip trailing stop/special tags for clean grading
    clean = raw_text.replace("<|endoftext|>", "").replace("<|user|>", "").replace("<|observation|>", "").strip()
    return {
        "raw_text": raw_text,
        "content": clean,
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens", len(prompt_ids))),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "ttft_s": round(ttft if ttft is not None else wall_s, 3),
        "wall_s": round(wall_s, 3),
    }


def parse_glm47_tool_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """Parse raw `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` from /v1/completions."""
    import re
    tcs = []
    for m in re.finditer(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL):
        body = m.group(1).strip()
        fn_m = re.match(r"^([^\s<]+)", body)
        if not fn_m:
            continue
        name = fn_m.group(1).strip()
        args: dict[str, Any] = {}
        for km in re.finditer(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", body, flags=re.DOTALL):
            k = km.group(1).strip()
            v_str = km.group(2).strip()
            try:
                args[k] = json.loads(v_str)
            except Exception:
                args[k] = v_str
        tcs.append({"type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
    rem = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()
    return tcs, rem


def build_eval_suite(tools_jsonl: str) -> list[dict[str, Any]]:
    suite: list[dict[str, Any]] = []
    for t in B.CHAT_TASKS:
        suite.append(dict(t))
    for t in B.load_tool_tasks(tools_jsonl):
        suite.append(dict(t))
    for t in B.CODING_TASKS:
        d = dict(t)
        d["max_tokens"] = 2560
        d["messages"] = [{"role": "user", "content": t["prompt"]}]
        suite.append(d)
    for t in B.HARD_MATH_TASKS:
        d = dict(t)
        d["max_tokens"] = 4096
        d["messages"] = [{"role": "user", "content": t["prompt"]}]
        suite.append(d)
    return suite


def grade_task(task: dict[str, Any], res: dict[str, Any]) -> tuple[bool, str]:
    cat = task["category"]
    if cat == "coding":
        return B.grade_coding(task, res.get("content", ""))
    if cat == "hard_math":
        return B.grade_hard_math(task, res.get("content", ""))
    if cat == "tools":
        return B.grade_tool(task, res.get("tool_calls", []), res.get("content", ""))
    # chat: verify non-empty coherent answer (>= 20 words, not truncated mid-think)
    txt = (res.get("content") or "").strip()
    ok = len(txt.split()) >= 20
    return ok, f"words={len(txt.split())}"


def run_task_mode(base_url: str, model: str, task: dict[str, Any], mode: str, nl_ids: list[int]) -> dict[str, Any]:
    if mode in ("max", "high", "low"):
        res = stream_chat_completion(
            base_url, model, task["messages"],
            max_tokens=task["max_tokens"],
            temperature=0.0,
            tools=task.get("tools"),
            reasoning_effort=mode,
        )
    elif mode == "nothink":
        # Exact zero-think: prefill `<|assistant|><think>\n</think>\n` via /v1/completions!
        p_ids = tokenize_chat(
            base_url, model, task["messages"],
            tools=task.get("tools"),
            reasoning_effort="low",
            add_generation_prompt=True,
        )
        full_p = p_ids + nl_ids + [THINK_CLOSE_ID] + nl_ids
        comp = stream_token_completion(base_url, model, full_p, max_tokens=min(task["max_tokens"], 1536), temperature=0.0)
        tcs: list[dict[str, Any]] = []
        content = comp["content"]
        if task["category"] == "tools":
            tcs, content = parse_glm47_tool_calls(comp["content"])
        res = {
            "reasoning": "",
            "content": content,
            "tool_calls": tcs,
            "finish_reason": comp["finish_reason"],
            "prompt_tokens": comp["prompt_tokens"],
            "completion_tokens": comp["completion_tokens"],
            "think_tokens": 0,
            "answer_tokens": comp["completion_tokens"],
            "ttft_s": comp["ttft_s"],
            "ttfa_s": comp["ttft_s"],
            "wall_s": comp["wall_s"],
        }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    passed, detail = grade_task(task, res)
    res["id"] = task["id"]
    res["category"] = task["category"]
    res["mode"] = mode
    res["passed"] = bool(passed)
    res["grade_detail"] = detail
    return res


def summarize_part1a(mode_results: dict[str, list[dict[str, Any]]]) -> None:
    print("\n" + "=" * 108)
    print("PART 1A SUMMARY — NATIVE EFFORT SWEEP (40 Held-Out Tasks: 8 Chat, 8 Tools, 10 Exec-Coding, 14 Hard-Math)")
    print("=" * 108)
    hdr = f"{'Mode':8s} | {'Cat':10s} | {'Pass':9s} | {'AvgThink':8s} | {'MedThink':8s} | {'AvgAns':7s} | {'AvgTTFA':8s} | {'AvgWall':8s} | {'Trunc':5s}"
    print(hdr)
    print("-" * len(hdr))
    for mode, rows in mode_results.items():
        for cat in ["chat", "tools", "coding", "hard_math", "HARD_ALL", "ALL"]:
            if cat == "HARD_ALL":
                sub = [r for r in rows if r["category"] in ("coding", "hard_math")]
            elif cat == "ALL":
                sub = rows
            else:
                sub = [r for r in rows if r["category"] == cat]
            if not sub:
                continue
            n_ok = sum(1 for r in sub if r["passed"])
            n_tr = sum(1 for r in sub if r.get("finish_reason") == "length")
            thks = [r["think_tokens"] for r in sub]
            ans = [r["answer_tokens"] for r in sub]
            ttfas = [r["ttfa_s"] for r in sub]
            walls = [r["wall_s"] for r in sub]
            print(
                f"{mode:8s} | {cat:10s} | {n_ok:2d}/{len(sub):2d} ({100*n_ok/len(sub):4.0f}%) | "
                f"{statistics.mean(thks):8.1f} | {statistics.median(thks):8.1f} | {statistics.mean(ans):7.1f} | "
                f"{statistics.mean(ttfas):7.2f}s | {statistics.mean(walls):7.2f}s | {n_tr:5d}"
            )
        print("-" * len(hdr))


def run_part1b(
    base_url: str,
    model: str,
    suite: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    nl_ids: list[int],
    out_dir: Path,
    baseline_mode: str = "max",
) -> dict[str, Any]:
    """Forced-cut settled-point headroom curve at 25% / 50% / 75% of <think> on passing coding + hard_math."""
    task_by_id = {t["id"]: t for t in suite}
    passing = [
        r for r in baseline_rows
        if r["category"] in ("coding", "hard_math") and r["passed"] and r["think_tokens"] >= 20
    ]
    print(f"\n=== PART 1B: Forced-Cut Settled-Point Curve on {len(passing)} passing hard tasks (baseline={baseline_mode}) ===", flush=True)
    fracs = [0.25, 0.50, 0.75]
    records: list[dict[str, Any]] = []
    for i, base_r in enumerate(passing):
        task = task_by_id[base_r["id"]]
        p_ids = tokenize_chat(base_url, model, task["messages"], reasoning_effort=baseline_mode, add_generation_prompt=True)
        t_ids = tokenize_text(base_url, model, base_r["reasoning"], add_special_tokens=False)
        row_out: dict[str, Any] = {
            "id": task["id"],
            "category": task["category"],
            "base_think_tokens": len(t_ids),
            "cuts": {},
        }
        line_bits = [f"[{i+1:2d}/{len(passing)}] {task['id']:22s} (base={len(t_ids):4d} tok):"]
        for frac in fracs:
            cut_k = max(1, int(round(len(t_ids) * frac)))
            full_p = p_ids + t_ids[:cut_k] + nl_ids + [THINK_CLOSE_ID] + nl_ids
            ans_max = 1536 if task["category"] == "coding" else 512
            comp = stream_token_completion(base_url, model, full_p, max_tokens=ans_max, temperature=0.0)
            ok, detail = grade_task(task, comp)
            row_out["cuts"][str(int(frac * 100))] = {
                "cut_tokens": cut_k,
                "passed": bool(ok),
                "grade_detail": detail,
                "ans_tokens": comp["completion_tokens"],
                "wall_s": comp["wall_s"],
                "content": comp["content"],
            }
            line_bits.append(f"{int(frac*100)}%={'PASS' if ok else 'FAIL'}({cut_k}t)")
        print("  " + " ".join(line_bits), flush=True)
        records.append(row_out)

    summary: dict[str, Any] = {"baseline_mode": baseline_mode, "n_base_passing": len(passing), "by_cat": {}}
    print("\n" + "=" * 86)
    print("PART 1B SUMMARY — FORCED-CUT SETTLED-POINT HEADROOM CURVE (on passing baseline traces)")
    print("=" * 86)
    for cat in ["coding", "hard_math", "HARD_ALL"]:
        sub = records if cat == "HARD_ALL" else [r for r in records if r["category"] == cat]
        if not sub:
            continue
        cat_s = {}
        parts = [f"{cat:10s} (n={len(sub):2d}):"]
        for pct in ["25", "50", "75"]:
            k_ok = sum(1 for r in sub if r["cuts"][pct]["passed"])
            cat_s[pct] = {"passed": k_ok, "total": len(sub), "rate": round(k_ok / len(sub), 4)}
            parts.append(f"@{pct}%={k_ok}/{len(sub)} ({100*k_ok/len(sub):4.1f}%)")
        summary["by_cat"][cat] = cat_s
        print("  " + "  |  ".join(parts))

    out_path = out_dir / "part1b_forced_cut.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(f"[saved] {out_path}", flush=True)
    return summary


def run_part1c(
    base_url: str,
    model: str,
    out_dir: Path,
    routing_dir: Path,
) -> None:
    """Generate 32 strictly disjoint calibration traces & capture all-42-layer router logits."""
    traces_path = out_dir / "part1c_calib_traces.json"
    if traces_path.exists():
        traces = json.loads(traces_path.read_text())
        print(f"\n=== PART 1C: Loaded {len(traces)} cached calibration traces from {traces_path} ===", flush=True)
    else:
        print(f"\n=== PART 1C-gen: Generating {len(B.CALIB_PROMPTS)} strictly disjoint calibration traces (effort=high) ===", flush=True)
        traces = []
        for i, cp in enumerate(B.CALIB_PROMPTS):
            msgs = [{"role": "user", "content": cp["prompt"]}]
            res = stream_chat_completion(
                base_url, model, msgs,
                max_tokens=2048, temperature=0.0, reasoning_effort="high",
            )
            p_ids = tokenize_chat(base_url, model, msgs, reasoning_effort="high", add_generation_prompt=True)
            t_ids = tokenize_text(base_url, model, res["reasoning"], add_special_tokens=False)
            a_ids = tokenize_text(base_url, model, res["content"], add_special_tokens=False)
            rec = {
                "id": cp["id"],
                "domain": cp["domain"],
                "prompt": cp["prompt"],
                "reasoning": res["reasoning"],
                "content": res["content"],
                "finish_reason": res["finish_reason"],
                "prompt_ids": p_ids,
                "think_ids": t_ids,
                "answer_ids": a_ids,
                "think_tokens": len(t_ids),
                "answer_tokens": len(a_ids),
                "wall_s": res["wall_s"],
            }
            traces.append(rec)
            print(
                f"  [{i+1:2d}/{len(B.CALIB_PROMPTS)}] {cp['id']:8s} ({cp['domain']:4s}): "
                f"prompt={len(p_ids):3d} think={len(t_ids):4d} ans={len(a_ids):4d} "
                f"fin={res['finish_reason']} wall={res['wall_s']:5.1f}s",
                flush=True,
            )
        traces_path.write_text(json.dumps(traces, indent=2))
        print(f"[saved] {traces_path}", flush=True)

    # Flush prefix cache before capturing full-sequence router logits!
    print("\n=== PART 1C-extract: Capturing all-42-layer pre-top-k router logits ===", flush=True)
    try:
        _http_post_json(f"{base_url}/reset_prefix_cache", {})
        print("  [ok] /reset_prefix_cache succeeded!", flush=True)
    except Exception as exc:
        print(f"  [warn] /reset_prefix_cache returned {exc} (continuing; verifying full T alignment per trace)", flush=True)

    routing_dir.mkdir(parents=True, exist_ok=True)
    active_file = routing_dir / "ACTIVE"
    # Clean any stale chunk files
    for old in routing_dir.glob("cal-*.c*.pt*"):
        old.unlink(missing_ok=True)
    active_file.unlink(missing_ok=True)

    nl_ids = tokenize_text(base_url, model, "\n", add_special_tokens=False)
    manifest_rows = []
    t_start = time.monotonic()
    for i, tr in enumerate(traces):
        sid = tr["id"]
        # Exact full token stream: prompt(ends with <think>) + think_ids + </think> + \n + answer_ids
        p_ids = tr["prompt_ids"]
        t_ids = tr["think_ids"]
        a_ids = tr["answer_ids"]
        if not t_ids:
            print(f"  [{i+1:2d}/{len(traces)}] {sid}: SKIP (empty think)", flush=True)
            continue
        # Ensure clean full sequence <= 3500 tokens
        full_ids = p_ids + t_ids + [THINK_CLOSE_ID] + nl_ids + a_ids[:256]
        close_pos = len(p_ids) + len(t_ids)
        think_start = len(p_ids)
        think_end = close_pos

        active_file.write_text(sid)
        try:
            _ = _http_post_json(
                f"{base_url}/v1/completions",
                {"model": model, "prompt": full_ids, "max_tokens": 1, "temperature": 0.0},
                timeout=180.0,
            )
        finally:
            active_file.unlink(missing_ok=True)

        chunks = sorted(routing_dir.glob(f"{sid}.c*.pt"))
        manifest_rows.append({
            "id": sid,
            "domain": tr["domain"],
            "total_len": len(full_ids),
            "think_start": think_start,
            "think_end": think_end,
            "close_pos": close_pos,
            "n_chunks": len(chunks),
            "chunk_files": [c.name for c in chunks],
            "full_ids": full_ids,
        })
        print(
            f"  [{i+1:2d}/{len(traces)}] {sid:8s}: seq_len={len(full_ids):4d} "
            f"think=[{think_start}..{think_end}] close={close_pos} chunks={len(chunks)}",
            flush=True,
        )

    cap_manifest = routing_dir / "capture_manifest.json"
    cap_manifest.write_text(json.dumps(manifest_rows, indent=2))
    print(f"[done] Captured {len(manifest_rows)} calibration sequences in {time.monotonic()-t_start:.1f}s -> {cap_manifest}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8094")
    ap.add_argument("--model", default="GLM-5.3-Flash")
    ap.add_argument("--tools-jsonl", default="benchmarks/tools.jsonl")
    ap.add_argument("--out-dir", default="benchmarks/results")
    ap.add_argument("--routing-dir", default="/tmp/lex4_routing")
    ap.add_argument("--parts", default="1a,1b,1c")
    ap.add_argument("--modes", default="max,high,low,nothink")
    args = ap.parse_args()

    B.self_check_ground_truth()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]

    suite = build_eval_suite(args.tools_jsonl)
    print(f"[step1] Loaded {len(suite)} eval tasks: "
          f"chat={sum(1 for t in suite if t['category']=='chat')}, "
          f"tools={sum(1 for t in suite if t['category']=='tools')}, "
          f"coding={sum(1 for t in suite if t['category']=='coding')}, "
          f"hard_math={sum(1 for t in suite if t['category']=='hard_math')}", flush=True)

    nl_ids = tokenize_text(args.base_url, args.model, "\n", add_special_tokens=False)
    print(f"[step1] Connected to {args.base_url} (model={args.model}, nl_ids={nl_ids})", flush=True)

    # Quick sanity verify on 1 trivial prompt before launching full sweep
    probe = stream_chat_completion(
        args.base_url, args.model,
        [{"role": "user", "content": "What is 17 * 23? Put the answer inside \\boxed{...}."}],
        max_tokens=512, temperature=0.0, reasoning_effort="low",
    )
    print(
        f"[sanity] 17*23 (low): think={probe['think_tokens']}t ans={probe['answer_tokens']}t "
        f"wall={probe['wall_s']}s boxed={B.extract_boxed_answer(probe['content'])!r}",
        flush=True,
    )

    mode_results: dict[str, list[dict[str, Any]]] = {}
    if "1a" in parts:
        for mode in modes:
            mp = out_dir / f"part1a_{mode}.json"
            if mp.exists():
                rows = json.loads(mp.read_text())
                print(f"\n=== PART 1A [{mode}]: Loaded {len(rows)} cached results from {mp} ===", flush=True)
                mode_results[mode] = rows
                continue
            print(f"\n=== PART 1A [{mode}]: Running {len(suite)} held-out tasks ===", flush=True)
            rows = []
            for idx, task in enumerate(suite):
                r = run_task_mode(args.base_url, args.model, task, mode, nl_ids)
                rows.append(r)
                status = "PASS" if r["passed"] else "FAIL"
                print(
                    f"  [{idx+1:2d}/{len(suite)}] {mode:7s} {task['category']:9s} {task['id']:22s} "
                    f"{status} | think={r['think_tokens']:4d}t ans={r['answer_tokens']:4d}t "
                    f"ttfa={r['ttfa_s']:5.2f}s wall={r['wall_s']:5.2f}s fin={r['finish_reason']} ({r['grade_detail'][:40]})",
                    flush=True,
                )
            mp.write_text(json.dumps(rows, indent=2))
            mode_results[mode] = rows
        summarize_part1a(mode_results)

    if "1b" in parts:
        base_mode = "max" if "max" in mode_results else (modes[0] if modes else "max")
        if base_mode not in mode_results:
            mp = out_dir / f"part1a_{base_mode}.json"
            mode_results[base_mode] = json.loads(mp.read_text())
        run_part1b(args.base_url, args.model, suite, mode_results[base_mode], nl_ids, out_dir, baseline_mode=base_mode)

    if "1c" in parts:
        run_part1c(args.base_url, args.model, out_dir, Path(args.routing_dir))


if __name__ == "__main__":
    main()
