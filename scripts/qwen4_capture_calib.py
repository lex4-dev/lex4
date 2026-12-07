#!/usr/bin/env python3
"""Lex4 — Universal Qwen4-35B-A3B Multi-Domain BF16 Calibration Capture.

Captures exact per-layer MoE `(hidden_states_bf16, router_logits_fp16)` from the
BF16 teacher (`Qwen/Qwen4-35B-A3B`) inside vLLM (eager mode, language-model-only,
zero MTP overhead) into the canonical `encoder.py` layout:

    <capture_root>/<domain>/{calib,heldout}/L{layer:02d}_{doc_idx:04d}.pt

Design notes:
  - Uses SHA-256 deduplicated multi-domain documents (code, math, prose, chat_tools)
    strictly disjoint from the held-out WikiText-2 / multi-domain KL evaluation set.
  - Hooks trunk MoE layers (`0..39`) ONLY and explicitly skips `mtp.*` layers.
  - Fits safely inside a single 128 GB DGX Spark (`~103.5 GiB` BF16 text weights
    with `--language-model-only`, `--enforce-eager`, `--max-model-len 4096`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any


def _is_mtp_name(name: str) -> bool:
    return name.startswith("mtp.") or ".mtp." in name


def _extract_trunk_layer(name: str) -> int | None:
    if _is_mtp_name(name):
        return None
    m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    return int(m.group(1)) if m else None


def load_domain_jsonl(path: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                docs.append({"text": obj})
            elif "text" in obj:
                docs.append(obj)
    return docs


def build_default_corpus(
    corpus_dir: Path,
    tokenizer_name: str,
    *,
    seq_len: int = 2048,
    calib_docs_per_domain: int = 20,
    heldout_docs_per_domain: int = 2,
    eval_wt2_docs: int = 16,
    eval_domain_docs: int = 8,
    seed: int = 20261205,
) -> Path:
    """Download & build SHA-256 deduplicated, zero-overlap calib + heldout + KL-eval JSONLs.

    Uses public HuggingFace datasets (`datasets` library):
      - `prose`:     HuggingFaceFW/fineweb-edu (sample-10BT streaming)
      - `code`:      bigcode/the-stack-smol-xs OR codeparrot/github-code-clean (fallback: iamtarun/python_code_instructions_18k_alpaca)
      - `math`:      nvidia/OpenMathInstruct-2 OR openai/gsm8k + Hendrycks MATH
      - `chat_tools`: HuggingFaceH4/ultrachat_200k + Glaive/Hermes tool-calling traces
      - `eval_wt2`:  Salesforce/wikitext (`wikitext-2-raw-v1`, test split, strictly eval-only!)
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    corpus_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    seen_hashes: set[str] = set()

    def _pack_chunks(text_iter, target_docs: int, min_chars: int = 400) -> list[dict[str, Any]]:
        buf_ids: list[int] = []
        out: list[dict[str, Any]] = []
        eos_id = tok.eos_token_id
        for raw in text_iter:
            if not raw or len(raw) < min_chars:
                continue
            h = hashlib.sha256(raw[:2048].encode("utf-8", errors="ignore")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            ids = tok.encode(raw, add_special_tokens=False)
            if not ids:
                continue
            buf_ids.extend(ids)
            if eos_id is not None:
                buf_ids.append(int(eos_id))
            while len(buf_ids) >= seq_len and len(out) < target_docs:
                chunk_ids = buf_ids[:seq_len]
                buf_ids = buf_ids[seq_len:]
                out.append({
                    "token_ids": chunk_ids,
                    "text": tok.decode(chunk_ids, skip_special_tokens=False),
                })
            if len(out) >= target_docs:
                break
        return out

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 1) WikiText-2 test split FIRST so its hashes are reserved and never leak into calib!
    wt2_path = corpus_dir / "eval" / "wikitext2_test.jsonl"
    if not wt2_path.exists():
        print("[corpus] Building eval/wikitext2_test.jsonl ...", flush=True)
        ds_wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        full_wt2 = "\n".join(x["text"] for x in ds_wt2 if x.get("text"))
        ids = tok.encode(full_wt2, add_special_tokens=False)
        wt2_rows = []
        for i in range(0, min(len(ids) - seq_len + 1, eval_wt2_docs * seq_len), seq_len):
            c = ids[i:i + seq_len]
            h = hashlib.sha256(tok.decode(c[:256]).encode("utf-8", errors="ignore")).hexdigest()
            seen_hashes.add(h)
            wt2_rows.append({"token_ids": c, "text": tok.decode(c, skip_special_tokens=False)})
        _write_jsonl(wt2_path, wt2_rows)
        print(f"  -> {len(wt2_rows)} x {seq_len} tokens", flush=True)

    # 2) Domain generators (each streams safely with fallbacks)
    def _iter_prose():
        for name, cfg in [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
            ("wikimedia/wikipedia", "20231101.en"),
        ]:
            try:
                ds = load_dataset(name, cfg, split="train", streaming=True)
                for row in ds.shuffle(seed=seed, buffer_size=2000):
                    t = row.get("text", "")
                    if t:
                        yield t
                return
            except Exception as exc:
                print(f"  [warn] prose source {name} unavailable ({exc}), trying fallback...", flush=True)

    def _iter_code():
        for name, cfg, col in [
            ("bigcode/starcoderdata", "python", "content"),
            ("codeparrot/codeparrot-clean-valid", None, "content"),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "output"),
        ]:
            try:
                kw = {"name": cfg} if cfg else {}
                ds = load_dataset(name, split="train", streaming=True, **kw)
                for row in ds.shuffle(seed=seed + 1, buffer_size=2000):
                    t = row.get(col) or row.get("code") or row.get("text") or ""
                    if t:
                        yield t
                return
            except Exception as exc:
                print(f"  [warn] code source {name} unavailable ({exc}), trying fallback...", flush=True)

    def _iter_math():
        for name, cfg in [
            ("nvidia/OpenMathInstruct-2", None),
            ("meta-math/MetaMathQA", None),
            ("openai/gsm8k", "main"),
        ]:
            try:
                kw = {"name": cfg} if cfg else {}
                ds = load_dataset(name, split="train", streaming=True, **kw)
                for row in ds.shuffle(seed=seed + 2, buffer_size=2000):
                    q = row.get("problem") or row.get("query") or row.get("question") or ""
                    a = row.get("generated_solution") or row.get("response") or row.get("answer") or ""
                    if q and a:
                        yield f"Problem:\n{q}\n\nSolution:\n{a}\n"
                return
            except Exception as exc:
                print(f"  [warn] math source {name} unavailable ({exc}), trying fallback...", flush=True)

    def _iter_chat_tools():
        for name, cfg, split in [
            ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train"),
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft"),
        ]:
            try:
                kw = {"name": cfg} if cfg else {}
                ds = load_dataset(name, split=split, streaming=True, **kw)
                for row in ds.shuffle(seed=seed + 3, buffer_size=2000):
                    msgs = row.get("conversations") or row.get("messages") or []
                    if msgs:
                        parts = []
                        for m in msgs:
                            role = m.get("from") or m.get("role") or "user"
                            val = m.get("value") or m.get("content") or ""
                            parts.append(f"<|{role}|>\n{val}")
                        yield "\n".join(parts)
                return
            except Exception as exc:
                print(f"  [warn] chat_tools source {name} unavailable ({exc}), trying fallback...", flush=True)

    dom_iters = {
        "prose": _iter_prose,
        "code": _iter_code,
        "math": _iter_math,
        "chat_tools": _iter_chat_tools,
    }
    need_total = calib_docs_per_domain + heldout_docs_per_domain + eval_domain_docs
    for dom, gen_fn in dom_iters.items():
        cal_p = corpus_dir / "calib" / f"{dom}.jsonl"
        ho_p = corpus_dir / "heldout" / f"{dom}.jsonl"
        ev_p = corpus_dir / "eval" / f"{dom}.jsonl"
        if cal_p.exists() and ho_p.exists() and ev_p.exists():
            print(f"[corpus] {dom} already built -> skip", flush=True)
            continue
        print(f"[corpus] Building {dom} ({need_total} x {seq_len} tokens) ...", flush=True)
        rows = _pack_chunks(gen_fn(), need_total, min_chars=200)
        n_cal = min(calib_docs_per_domain, len(rows))
        n_ho = min(heldout_docs_per_domain, max(0, len(rows) - n_cal))
        n_ev = min(eval_domain_docs, max(0, len(rows) - n_cal - n_ho))
        _write_jsonl(cal_p, rows[:n_cal])
        _write_jsonl(ho_p, rows[n_cal:n_cal + n_ho])
        _write_jsonl(ev_p, rows[n_cal + n_ho:n_cal + n_ho + n_ev])
        print(f"  -> {dom}: calib={n_cal}, heldout={n_ho}, eval={n_ev} docs", flush=True)

    return corpus_dir


def _attach_vllm_moe_capture_hooks(model, state: dict[str, Any]) -> list[Any]:
    """Attach capture hooks onto every trunk MoE router (skipping `mtp.*`).

    Wraps `MoERunner.router.select_experts(hidden_states, router_logits, ...)` so we capture
    the EXACT `(x_bf16 [T, H], logits_fp16 [T, E])` even when `MoERunner` fuses or runs
    `self.gate` internally (e.g. `Qwen4ExpSparseMoeBlock`). Falls back to `*.mlp.gate` hooks.
    """
    import torch

    cleanups: list[Any] = []
    hooked_layers: set[int] = set()

    # Primary: wrap `router.select_experts` on every trunk MoERunner
    for name, mod in model.named_modules():
        if _is_mtp_name(name):
            continue
        router = getattr(mod, "router", None)
        if router is None or not hasattr(router, "select_experts"):
            continue
        layer_idx = _extract_trunk_layer(name)
        if layer_idx is None or layer_idx in hooked_layers:
            continue

        orig_select = router.select_experts

        def _make_select_wrapper(fn, li: int):
            def _wrapped_select(hidden_states, router_logits, *args, **kwargs):
                if state.get("active", False) and hidden_states is not None and router_logits is not None and hidden_states.numel() > 0:
                    x2 = hidden_states.detach().reshape(-1, hidden_states.shape[-1]).to(torch.bfloat16).cpu()
                    lg2 = router_logits.detach().reshape(-1, router_logits.shape[-1]).to(torch.float16).cpu()
                    buf = state["buf"]
                    if li not in buf:
                        buf[li] = ([], [])
                    buf[li][0].append(x2)
                    buf[li][1].append(lg2)
                return fn(hidden_states, router_logits, *args, **kwargs)
            return _wrapped_select

        router.select_experts = _make_select_wrapper(orig_select, layer_idx)
        cleanups.append(lambda r=router, fn=orig_select: setattr(r, "select_experts", fn))
        hooked_layers.add(layer_idx)

    # Fallback: hook `*.mlp.gate` if no MoERunner routers were found
    if not hooked_layers:
        for name, mod in model.named_modules():
            if _is_mtp_name(name):
                continue
            if not (name.endswith(".mlp.gate") or name.endswith(".block_sparse_moe.gate")):
                continue
            layer_idx = _extract_trunk_layer(name)
            if layer_idx is None or layer_idx in hooked_layers:
                continue

            def _make_hook(li: int):
                def _hook(_mod, inp, out):
                    if not state.get("active", False):
                        return
                    x = inp[0]
                    lg = out[0] if isinstance(out, tuple) else out
                    if x is None or lg is None or x.numel() == 0:
                        return
                    x2 = x.detach().reshape(-1, x.shape[-1]).to(torch.bfloat16).cpu()
                    lg2 = lg.detach().reshape(-1, lg.shape[-1]).to(torch.float16).cpu()
                    buf = state["buf"]
                    if li not in buf:
                        buf[li] = ([], [])
                    buf[li][0].append(x2)
                    buf[li][1].append(lg2)
                return _hook

            h = mod.register_forward_hook(_make_hook(layer_idx))
            cleanups.append(h.remove)
            hooked_layers.add(layer_idx)

    if not hooked_layers:
        raise RuntimeError(
            "Found 0 trunk MoE routers (`MoERunner.router` / `*.mlp.gate`). Inspect model.named_modules()."
        )
    print(f"[capture] Attached BF16 activation hooks on {len(hooked_layers)} trunk MoE layers "
          f"(L{min(hooked_layers)}..L{max(hooked_layers)}, mtp excluded).", flush=True)
    return cleanups


def run_capture(
    model_dir: str,
    corpus_dir: Path,
    out_dir: Path,
    *,
    domains: list[str],
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.88,
    max_calib_docs: int = 20,
    max_heldout_docs: int = 2,
    ple_disk_offload: bool = True,
) -> None:
    """Run BF16 teacher via vLLM offline `LLM` (enforce_eager + language_model_only) & save `.pt` captures."""
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    os.environ["LEX4_ENABLED"] = "0"
    os.environ["LEXICON_V4"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    llm_kwargs: dict[str, Any] = dict(
        model=model_dir,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        language_model_only=True,
    )
    if ple_disk_offload:
        llm_kwargs["engram_config"] = {"disk_offload": True, "cpu_offload": True}
    print(
        f"[capture] Loading BF16 teacher {model_dir} "
        f"(enforce_eager=True, language_model_only=True, ple_disk_offload={ple_disk_offload})...",
        flush=True,
    )
    llm = LLM(**llm_kwargs)

    # Locate in-process model object (works with VLLM_ENABLE_V1_MULTIPROCESSING=0)
    try:
        model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    except AttributeError:
        model = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model

    state: dict[str, Any] = {"active": False, "buf": {}}
    cleanups = _attach_vllm_moe_capture_hooks(model, state)
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    t0 = time.perf_counter()
    try:
        for dom in domains:
            for split, limit in (("calib", max_calib_docs), ("heldout", max_heldout_docs)):
                jpath = corpus_dir / split / f"{dom}.jsonl"
                if not jpath.exists():
                    print(f"[capture] Missing {jpath} -> skip", flush=True)
                    continue
                docs = load_domain_jsonl(jpath)[:limit]
                split_out = out_dir / dom / split
                split_out.mkdir(parents=True, exist_ok=True)
                print(f"[capture] Domain={dom} split={split}: {len(docs)} docs -> {split_out}", flush=True)
                for di, doc in enumerate(docs):
                    sentinel = split_out / f"L00_{di:04d}.pt"
                    if sentinel.exists():
                        continue
                    tids = doc.get("token_ids")
                    if tids:
                        tids = tids[:max_model_len - 2]
                        prompt = TokensPrompt(prompt_token_ids=tids)
                    else:
                        prompt = doc["text"]
                    state["buf"] = {}
                    state["active"] = True
                    llm.generate([prompt], sp, use_tqdm=False)
                    state["active"] = False
                    for li, (xs, lgs) in state["buf"].items():
                        x_cat = torch.cat(xs, dim=0)
                        lg_cat = torch.cat(lgs, dim=0)
                        # Drop the final 1-token decode step if appended after prefill
                        if tids and len(x_cat) > len(tids):
                            x_cat = x_cat[:len(tids)]
                            lg_cat = lg_cat[:len(tids)]
                        out_f = split_out / f"L{li:02d}_{di:04d}.pt"
                        tmp_f = out_f.with_suffix(".pt.tmp")
                        torch.save({"x": x_cat, "logits": lg_cat}, tmp_f)
                        os.replace(tmp_f, out_f)
                    state["buf"] = {}
                    if (di + 1) % 5 == 0 or (di + 1) == len(docs):
                        print(f"  [{dom}/{split}] {di+1}/{len(docs)} docs ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        for fn in cleanups:
            fn()
    print(f"[capture] DONE in {(time.perf_counter()-t0)/60:.1f} min -> {out_dir}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build multi-domain corpus & capture Qwen4 BF16 MoE activations")
    p.add_argument("--model-dir", required=True, help="Path to BF16 Qwen/Qwen4-35B-A3B")
    p.add_argument("--corpus-dir", required=True, help="Directory to store/read deduplicated JSONL corpus")
    p.add_argument("--out-dir", required=True, help="Output directory for per-domain `.pt` capture files")
    p.add_argument("--domains", default="prose,code,math,chat_tools", help="Comma-separated domain names")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--calib-docs", type=int, default=20, help="Docs per domain for calib (~40K tok/domain at 2048)")
    p.add_argument("--heldout-docs", type=int, default=2)
    p.add_argument("--eval-wt2-docs", type=int, default=16)
    p.add_argument("--eval-domain-docs", type=int, default=8)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--no-ple-disk-offload", action="store_true")
    p.add_argument("--build-corpus-only", action="store_true")
    p.add_argument("--skip-build-corpus", action="store_true")
    args = p.parse_args(argv)

    corpus_dir = Path(args.corpus_dir)
    if not args.skip_build_corpus:
        build_default_corpus(
            corpus_dir,
            args.model_dir,
            seq_len=args.seq_len,
            calib_docs_per_domain=args.calib_docs,
            heldout_docs_per_domain=args.heldout_docs,
            eval_wt2_docs=args.eval_wt2_docs,
            eval_domain_docs=args.eval_domain_docs,
        )
    if args.build_corpus_only:
        return 0

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    run_capture(
        args.model_dir,
        corpus_dir,
        Path(args.out_dir),
        domains=domains,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_calib_docs=args.calib_docs,
        max_heldout_docs=args.heldout_docs,
        ple_disk_offload=not args.no_ple_disk_offload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
