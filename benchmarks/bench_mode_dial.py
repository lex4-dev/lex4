#!/usr/bin/env python3
"""Lexicon v4.4 Live Quality<->Speed<->NVMe Mode Dial & RAM Budget Benchmark Driver.

Tests live per-request switching (`fast` / `balanced` / `exact`) via native vLLM
`vllm_xargs={"lexicon_mode": ...}` on the 40-task held-out suite (`chat`, `tools`,
`coding`, `hard_math`) and captures exact per-category quality, TTFT, TTFA, decode tok/s,
NVMe GB read, pager load counts, and host free RAM / swap.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))
import suite as B  # noqa: E402
import eval_runner as R  # noqa: E402


def read_pager_stats(stats_file: str | None) -> dict[str, Any]:
    if not stats_file:
        return {}
    p = Path(stats_file)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def read_meminfo_gib() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        kv = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                val = parts[1].strip().split()[0]
                kv[parts[0]] = int(val)
        avail = kv.get("MemAvailable", 0) / (1024.0 * 1024.0)
        tot = kv.get("MemTotal", 0) / (1024.0 * 1024.0)
        sw_tot = kv.get("SwapTotal", 0) / (1024.0 * 1024.0)
        sw_free = kv.get("SwapFree", 0) / (1024.0 * 1024.0)
        out = {
            "mem_total_gib": round(tot, 2),
            "mem_avail_gib": round(avail, 2),
            "swap_used_mib": round((sw_tot - sw_free) * 1024.0, 1),
        }
    except Exception:
        pass
    return out


def diff_stats(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    if not before or not after:
        return {}
    keys = [
        "steps", "total_misses_seen", "total_commits", "prefill_loads",
        "exact_decode_steps", "exact_decode_loads", "exact_wave_passes",
        "decode_commits", "evictions",
    ]
    d: dict[str, Any] = {}
    for k in keys:
        if k in after:
            d[k] = int(after.get(k, 0)) - int(before.get(k, 0))
    d["nvme_gb_read"] = round(float(after.get("nvme_gb_read", 0.0)) - float(before.get("nvme_gb_read", 0.0)), 3)
    bm = before.get("mode_steps") or {}
    am = after.get("mode_steps") or {}
    d["mode_steps"] = {m: int(am.get(m, 0)) - int(bm.get(m, 0)) for m in ("fast", "balanced", "exact")}
    return d


def reset_prefix_cache(base_url: str) -> None:
    try:
        R._http_post_json(f"{base_url}/reset_prefix_cache", {})
    except Exception:
        pass


def run_smoke(base_url: str, model: str, stats_file: str | None) -> int:
    print("=== LEXICON v4.4 LIVE MODE SWITCHING SMOKE TEST ===", flush=True)
    seq = [
        ("fast", "Explain in two sentences why SSDs are faster than HDDs."),
        ("balanced", "What is 17 * 23? Answer briefly."),
        ("exact", "Compute the sum of squares of the first 10 positive integers. Give the exact final number."),
        ("fast", "Name three countries in South America."),
    ]
    all_ok = True
    for mode, prompt in seq:
        reset_prefix_cache(base_url)
        st0 = read_pager_stats(stats_file)
        res = R.stream_chat_completion(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
            reasoning_effort="low",
            extra_body={"vllm_xargs": {"lexicon_mode": mode}},
        )
        time.sleep(0.15)
        st1 = read_pager_stats(stats_file)
        delta = diff_stats(st0, st1)
        dec_s = max(res["wall_s"] - res["ttft_s"], 1e-3)
        dec_tps = max(res["completion_tokens"] - 1, 0) / dec_s if res["completion_tokens"] > 1 else 0.0
        ms = delta.get("mode_steps", {})
        print(
            f"  [{mode:8s}] toks={res['completion_tokens']:3d} ttft={res['ttft_s']:5.2f}s "
            f"wall={res['wall_s']:5.2f}s dec={dec_tps:5.1f}tok/s | "
            f"mode_steps={ms} prefill_ld={delta.get('prefill_loads', '?')} "
            f"ex_dec_ld={delta.get('exact_decode_loads', '?')} "
            f"nvme={delta.get('nvme_gb_read', '?')}GB | ans={res['content'].strip()[:60]!r}",
            flush=True,
        )
        if stats_file and ms.get(mode, 0) <= 0:
            print(f"  ERROR: expected mode_steps[{mode}] > 0, got {ms}", flush=True)
            all_ok = False
        if mode == "fast" and stats_file and delta.get("prefill_loads", 0) != 0:
            print(f"  ERROR: fast mode should do 0 prefill_loads, got {delta}", flush=True)
            all_ok = False
        if mode == "exact" and stats_file and delta.get("exact_decode_steps", 0) <= 0:
            print(f"  ERROR: exact mode should record exact_decode_steps > 0, got {delta}", flush=True)
            all_ok = False
    print(f"SMOKE RESULT: {'PASS' if all_ok else 'FAIL'}", flush=True)
    return 0 if all_ok else 1


def summarize_rows(label: str, rows: list[dict[str, Any]], pager_delta: dict[str, Any], mem: dict[str, float]) -> dict[str, Any]:
    cats = ["chat", "tools", "coding", "hard_math"]
    present = [c for c in cats if any(r["category"] == c for r in rows)]
    by_cat: dict[str, Any] = {}
    print("\n" + "=" * 116, flush=True)
    print(f"SUMMARY — {label} ({len(rows)} tasks) | avail={mem.get('mem_avail_gib','?')}GiB swap={mem.get('swap_used_mib','?')}MiB", flush=True)
    if pager_delta:
        print(
            f"  Pager delta: nvme_gb={pager_delta.get('nvme_gb_read')}GB, "
            f"prefill_loads={pager_delta.get('prefill_loads')}, "
            f"exact_dec_loads={pager_delta.get('exact_decode_loads')}, "
            f"decode_commits={pager_delta.get('decode_commits')}, "
            f"evictions={pager_delta.get('evictions')}, "
            f"mode_steps={pager_delta.get('mode_steps')}",
            flush=True,
        )
    print("=" * 116, flush=True)
    print(
        f"{'Cat':10s} | {'Pass':11s} | {'DecTok/s':9s} | {'EffTok/s':9s} | {'AvgTTFT':8s} | {'AvgTTFA':8s} | {'AvgWall':8s} | {'AvgThink':8s} | {'Trunc':5s}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for c in present + ["ALL"]:
        sub = rows if c == "ALL" else [r for r in rows if r["category"] == c]
        n = len(sub)
        npas = sum(1 for r in sub if r["passed"])
        tot_tok = sum(r["completion_tokens"] for r in sub)
        tot_dec_tok = sum(max(r["completion_tokens"] - 1, 0) for r in sub)
        tot_dec_s = sum(max(r["wall_s"] - r["ttft_s"], 1e-3) for r in sub if r["completion_tokens"] > 1)
        tot_wall = sum(r["wall_s"] for r in sub)
        dec_tps = tot_dec_tok / max(tot_dec_s, 1e-3)
        eff_tps = tot_tok / max(tot_wall, 1e-3)
        avg_ttft = statistics.mean(r["ttft_s"] for r in sub)
        avg_ttfa = statistics.mean(r["ttfa_s"] for r in sub)
        avg_wall = statistics.mean(r["wall_s"] for r in sub)
        avg_th = statistics.mean(r["think_tokens"] for r in sub)
        trunc = sum(1 for r in sub if r.get("finish_reason") == "length")
        print(
            f"{c:10s} | {npas:2d}/{n:<2d} ({100*npas/n:4.1f}%) | {dec_tps:7.2f}   | {eff_tps:7.2f}   | "
            f"{avg_ttft:6.2f}s  | {avg_ttfa:6.2f}s  | {avg_wall:6.2f}s  | {avg_th:6.1f}t  | {trunc:5d}",
            flush=True,
        )
        by_cat[c] = {
            "passed": npas,
            "total": n,
            "pass_pct": round(100.0 * npas / max(n, 1), 1),
            "decode_tok_s": round(dec_tps, 2),
            "eff_tok_s": round(eff_tps, 2),
            "avg_ttft_s": round(avg_ttft, 3),
            "avg_ttfa_s": round(avg_ttfa, 3),
            "avg_wall_s": round(avg_wall, 3),
            "total_wall_s": round(tot_wall, 2),
            "avg_think_tokens": round(avg_th, 1),
            "truncations": trunc,
        }
    print("=" * 116, flush=True)
    return by_cat


def run_eval(args) -> int:
    suite = R.build_eval_suite(args.tools_jsonl)
    want_cats = {c.strip() for c in args.categories.split(",") if c.strip()}
    suite = [t for t in suite if t["category"] in want_cats]
    label = args.out_name or f"{args.budget_label}_{args.lexicon_mode}_{args.effort}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_file = out_dir / f"{label}.partial.jsonl"
    partial_file.write_text("")
    print(
        f"\n>>> STARTING EVAL: {label} ({len(suite)} tasks, mode={args.lexicon_mode}, effort={args.effort})",
        flush=True,
    )
    reset_prefix_cache(args.base_url)
    st_start = read_pager_stats(args.stats_file)
    rows: list[dict[str, Any]] = []
    cat_deltas: dict[str, Any] = {}
    cur_cat = None
    st_cat = st_start

    for idx, task in enumerate(suite, 1):
        cat = task["category"]
        if cur_cat is not None and cat != cur_cat:
            st_now = read_pager_stats(args.stats_file)
            cat_deltas[cur_cat] = diff_stats(st_cat, st_now)
            st_cat = st_now
        cur_cat = cat

        res = R.stream_chat_completion(
            args.base_url,
            args.model,
            task["messages"],
            max_tokens=task["max_tokens"],
            temperature=0.0,
            tools=task.get("tools"),
            reasoning_effort=args.effort,
            extra_body={"vllm_xargs": {"lexicon_mode": args.lexicon_mode}},
        )
        passed, detail = R.grade_task(task, res)
        dec_s = max(res["wall_s"] - res["ttft_s"], 1e-3)
        dec_tps = max(res["completion_tokens"] - 1, 0) / dec_s if res["completion_tokens"] > 1 else 0.0
        row = {
            "id": task["id"],
            "category": cat,
            "lexicon_mode": args.lexicon_mode,
            "effort": args.effort,
            "passed": bool(passed),
            "grade_detail": detail,
            "finish_reason": res["finish_reason"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "think_tokens": res["think_tokens"],
            "answer_tokens": res["answer_tokens"],
            "ttft_s": res["ttft_s"],
            "ttfa_s": res["ttfa_s"],
            "wall_s": res["wall_s"],
            "decode_tok_s": round(dec_tps, 2),
        }
        rows.append(row)
        with partial_file.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        mark = "PASS" if passed else "FAIL"
        print(
            f"  [{idx:2d}/{len(suite)}] {task['id']:22s} ({cat:9s}) {mark} | "
            f"tok={row['completion_tokens']:4d} (th={row['think_tokens']:4d}) | "
            f"ttft={row['ttft_s']:5.2f}s wall={row['wall_s']:6.2f}s dec={dec_tps:5.1f}t/s | {detail[:55]}",
            flush=True,
        )

    time.sleep(0.15)
    st_end = read_pager_stats(args.stats_file)
    if cur_cat is not None:
        cat_deltas[cur_cat] = diff_stats(st_cat, st_end)
    total_delta = diff_stats(st_start, st_end)
    mem = read_meminfo_gib()
    summary = summarize_rows(label, rows, total_delta, mem)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{label}.json"
    out_file.write_text(json.dumps({
        "label": label,
        "budget_label": args.budget_label,
        "lexicon_mode": args.lexicon_mode,
        "effort": args.effort,
        "mem": mem,
        "pager_delta": total_delta,
        "cat_pager_deltas": cat_deltas,
        "summary": summary,
        "rows": rows,
    }, indent=2))
    print(f"[saved] {out_file}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "eval"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="GLM-5.3-Flash")
    ap.add_argument("--stats-file", default="")
    ap.add_argument("--tools-jsonl", default="benchmarks/tools.jsonl")
    ap.add_argument("--lexicon-mode", default="balanced")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--budget-label", default="86gb")
    ap.add_argument("--out-name", default="")
    ap.add_argument("--categories", default="chat,tools,coding,hard_math")
    ap.add_argument("--out-dir", default="benchmarks/results")
    args = ap.parse_args()
    if args.phase == "smoke":
        return run_smoke(args.base_url, args.model, args.stats_file or None)
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
