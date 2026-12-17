#!/usr/bin/env python3
"""Wave v53/v54 Data Pipeline: Real v51 Rollout Generator + Fisher Probe + Unified Eager Replay.

Three modes:
  1. `--mode rollout`: Generates diverse real DeepSeek-V4.1 rollouts (thinking + code + tools +
     math + prose + JSON) via concurrent HTTP requests (`BS=4`, `T=1.0, top_p=0.95`). Resumable!
  2. `--mode fisher`: Runs forward-only Hutchinson Fisher KL probe across all 40 layers
     (`KL(p_clean || p(h_L + eps))` via `LEX4_FISHER_PROBE_CTRL`) and saves `v54_fisher.json`.
  3. `--mode replay`: Replays the collected rollouts through an eager, no-prefix-cache server to
     simultaneously dump:
       - `v53_trace/` (`aux_hidden` `[T,3,5120]` + exact `top64` target log-probs for F2 DSpark)
       - `v54_calib/` (per-layer MoE `x` + `router_logits` for F3 2.55 bpw + 1-layer Glue)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

# Diverse multi-domain prompt bank (40% code/tools, 30% math/reasoning, 20% prose/chat, 10% JSON)
_PROMPTS: list[tuple[str, str, str | None]] = [
    # --- Code + Agentic Systems + Tools (40%) ---
    ("code", "Write a production-grade Python async connection pool with exponential backoff, health checks, circuit breaking, and graceful shutdown. Explain edge cases before coding.", "high"),
    ("code", "Implement a lock-free SPSC ring buffer in C++20 with cache-line padding, acquire/release memory ordering, and batch enqueue/dequeue methods. Include unit test assertions.", "high"),
    ("code", "Design and implement a Rust B+ tree in-memory index supporting range scans, prefix compression, and split/merge rebalancing.", "high"),
    ("code", "Write a CUDA kernel in C++ for fused RMSNorm + residual addition + FP8 E4M3 dynamic per-row quantization using warp shuffles.", "high"),
    ("code", "Debug this concurrency bug: an async worker queue intermittently deadlocks when cancellation races with a semaphore release during graceful drain. Diagnose root causes and provide a minimal fixed Python implementation.", "high"),
    ("code", "Build a TypeScript parser combinator library from scratch that parses arithmetic expressions, let-bindings, lambdas, and reports line/column diagnostics.", "high"),
    ("code", "Write a Go HTTP reverse proxy with per-tenant token-bucket rate limiting, streaming SSE pass-through, and zero-allocation header rewriting.", "high"),
    ("code", "Implement a Python bytecode peephole optimizer that folds constant arithmetic, removes dead jumps, and eliminates redundant LOAD/STORE pairs on a custom stack VM.", "high"),
    ("code", "Write a PostgreSQL migration and query optimization guide for a 500M-row time-series ledger table: partitioning, BRIN vs B-tree indexes, vacuum tuning, and CTE materialization traps.", "medium"),
    ("code", "Implement a Triton kernel for block-sparse FlashAttention with causal masking and dynamic top-k block selection, explaining tile sizing and shared-memory bank conflicts.", "high"),
    ("code", "You have tools `read_file(path)`, `grep(pattern, path)`, `run_tests(cmd)`, and `patch_file(path, diff)`. Walk through how you would investigate a flaky integration test in a distributed KV store, emit realistic tool-call plans, and write the final fix.", "medium"),
    ("code", "Write a clean Linux io_uring C wrapper for asynchronous O_DIRECT block reads with submission queue polling, registered buffers, and completion batching.", "high"),
    ("code", "Implement a Merkle-Patricia trie in Python with proof generation, proof verification, and compact RLP-style serialization.", "high"),
    ("code", "Create a compiler pass in Python that lowers a simple SSA IR to register-allocated x86-64 assembly using linear scan register allocation with spill slots.", "high"),
    ("code", "Write a Python library for deterministic streaming JSON parsing that handles truncated chunks, escaped unicode surrogate pairs, and nested objects without loading the full payload.", "medium"),
    ("code", "Implement a Raft consensus log replication state machine in Go (AppendEntries, RequestVote, snapshot installation, term monotonicity) with thorough commentary.", "high"),
    # --- Math & Reasoning (30%) ---
    ("math", "Prove that the harmonic series diverges in two distinct ways, then derive the Euler-Mascheroni constant asymptotic expansion up to O(1/n^2) using Euler-Maclaurin summation.", "high"),
    ("math", "Solve carefully: A fair 6-sided die is rolled repeatedly until the sum of the last two rolls is 7, or two consecutive 6s appear. Find the exact expected number of rolls using a Markov chain.", "high"),
    ("math", "Derive the Fisher information matrix for a categorical distribution parameterized by logits z, prove that E[KL(p(z) || p(z + eps))] = (sigma^2 / 2) tr(F) + O(sigma^4), and discuss numerical conditioning.", "high"),
    ("math", "Find all positive integer solutions (x, y, z) to 1/x + 1/y + 1/z = 1/2 with x <= y <= z. Show every bounding step rigorously.", "high"),
    ("math", "Derive the optimal Bellman stopping rule for variable-depth speculative decoding when draft acceptance probabilities S_1 >= S_2 >= ... >= S_d are known and verification step latency is T_base + c * snap(1 + k).", "high"),
    ("math", "Compute the eigenvalues and singular values of a circulant matrix generated by [a, b, 0, ..., 0, b] of size n x n, and evaluate its condition number as a function of a/b.", "high"),
    ("math", "A satellite orbits a spherical planet of radius R in an elliptical orbit with perigee altitude h1 and apogee altitude h2. Derive the delta-v needed for a Hohmann transfer to a circular orbit at altitude h3 > h2.", "high"),
    ("math", "Prove the Cauchy-Schwarz inequality, Holder's inequality, and Minkowski's inequality cleanly from Young's inequality, giving exact equality conditions for each.", "high"),
    ("math", "In a game of n rounds, at each round you may either collect $1 with certainty or gamble: with probability p you double your current bankroll, else lose half. Analyze the optimal strategy maximizing expected log-wealth.", "high"),
    ("math", "Derive the exact variance reduction of antithetic variates and control variates for Monte Carlo estimation of integral_0^1 exp(x^2) dx, and quantify the speedup factor.", "high"),
    ("math", "Prove that every finite subgroup of the multiplicative group of a field is cyclic, and apply this to count the number of primitive roots modulo 97.", "high"),
    ("math", "Analyze the convergence rate of Nesterov accelerated gradient descent vs heavy-ball momentum on an L-smooth, mu-strongly convex quadratic, showing the exact spectral radius.", "high"),
    # --- Prose / Technical Writing / Chat (20%) ---
    ("prose", "Write a clear, deeply informed essay comparing unified-memory LPDDR5X SoC workstations to discrete HBM datacenter GPUs for local sparse MoE inference, focusing on roofline economics and memory hierarchy.", "medium"),
    ("prose", "Explain how modern NVMe SSDs manage wear leveling, FTL mapping tables, SLC write caches, and why random 4 KiB reads scale so differently from sequential 128 KiB direct I/O.", "low"),
    ("prose", "Write a crisp technical postmortem template and fill it out with a realistic incident involving a subtle cache invalidation race condition during a rolling deployment.", "low"),
    ("prose", "Explain the historical evolution of maritime navigation from dead reckoning and magnetic compasses to Harrison's marine chronometer and modern GNSS constellations.", "low"),
    ("prose", "Draft a concise, practical engineering RFC proposing a phased migration from synchronous RPC microservices to an event-sourced architecture with idempotent consumers.", "medium"),
    ("prose", "Explain how human circadian rhythms interact with adenosine accumulation, cortisol awakening response, and blue-spectrum retinal ganglion cells in clear, accessible prose.", "low"),
    ("prose", "Compare the design philosophies of SQLite, DuckDB, and ClickHouse across storage layout, vectorized execution, concurrency control, and ideal deployment footprints.", "medium"),
    ("prose", "Write a short, vivid story set aboard an automated deep-sea cable repair vessel during a North Atlantic storm, focusing on sensory detail and understated dialogue.", "low"),
    # --- Structured JSON / Tool Payloads (10%) ---
    ("json", "Return a comprehensive valid JSON object modeling an enterprise cloud infrastructure inventory with 4 regions, 12 services, SLO targets, alert routing policies, and dependency graphs.", "low"),
    ("json", "Generate a valid JSON Schema (draft 2020-12) for a multi-currency financial ledger transaction API including split legs, idempotency keys, FX quotes, and audit metadata, plus 3 realistic example payloads.", "medium"),
    ("json", "Produce a detailed JSON OpenAPI 3.1 specification snippet for a distributed job scheduler with endpoints for job submission, cancellation, log streaming, and worker heartbeats.", "low"),
    ("json", "Output a structured JSON dataset of 15 realistic software benchmark configurations comparing quantization bit-widths, KV-cache formats, batch sizes, latency percentiles, and memory footprints.", "low"),
]


def _http_post(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_model_id(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=15) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    return d["data"][0]["id"]


def run_rollout(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_id = _get_model_id(args.base_url)

    done_keys: set[str] = set()
    total_tokens = 0
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                done_keys.add(obj["id"])
                total_tokens += int(obj.get("total_tokens", 0))
    print(f"[rollout] model={model_id} existing={len(done_keys)} docs ({total_tokens:,} tokens)", flush=True)

    # Expand prompt schedule with varied seeds/angles until target tokens reached
    angle_suffixes = [
        "",
        " Include concrete numerical examples and failure-mode analysis.",
        " Contrast two alternative designs and justify your final recommendation.",
        " Be thorough and step through every non-trivial detail.",
        " Focus on production edge cases, performance trade-offs, and verification tests.",
    ]
    jobs: list[tuple[str, str, str, str | None, int]] = []
    for rep, suf in enumerate(angle_suffixes):
        for pi, (dom, prompt, eff) in enumerate(_PROMPTS):
            jid = f"{dom}_r{rep}_p{pi:02d}"
            if jid in done_keys:
                continue
            jobs.append((jid, dom, prompt + suf, eff, 1000 + rep * 100 + pi))

    def _one_job(job: tuple[str, str, str, str | None, int]) -> dict[str, Any] | None:
        jid, dom, prompt, eff, seed = job
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": seed,
        }
        if eff:
            body["reasoning_effort"] = eff
        t0 = time.perf_counter()
        try:
            resp = _http_post(f"{args.base_url}/v1/chat/completions", body, timeout=360.0)
        except Exception as exc:
            print(f"[rollout] WARN {jid} failed: {exc}", flush=True)
            return None
        dt = time.perf_counter() - t0
        ch = resp["choices"][0]["message"]
        content = ch.get("content") or ""
        reasoning = ch.get("reasoning") or ch.get("reasoning_content") or ""
        usage = resp.get("usage") or {}
        c_tok = int(usage.get("completion_tokens", 0))
        p_tok = int(usage.get("prompt_tokens", 0))
        # Build canonical DeepSeek-V4.1 assistant text preserving thinking tags for faithful replay
        if reasoning:
            full_text = f"<｜User｜>{prompt}<｜Assistant｜><think>\n{reasoning}\n</think>{content}<｜end▁of▁sentence｜>"
        else:
            full_text = f"<｜User｜>{prompt}<｜Assistant｜></think>{content}<｜end▁of▁sentence｜>"
        return {
            "id": jid,
            "domain": dom,
            "effort": eff or "default",
            "prompt": prompt,
            "reasoning": reasoning,
            "content": content,
            "text": full_text,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "elapsed_s": round(dt, 2),
        }

    t_start = time.perf_counter()
    written = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs: set[concurrent.futures.Future] = set()
        job_it = iter(jobs)
        while total_tokens < args.target_tokens:
            while len(futs) < args.concurrency:
                try:
                    j = next(job_it)
                except StopIteration:
                    break
                futs.add(pool.submit(_one_job, j))
            if not futs:
                break
            done, futs = concurrent.futures.wait(futs, return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                rec = f.result()
                if rec is None:
                    continue
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_tokens += int(rec["total_tokens"])
                written += 1
                el = time.perf_counter() - t_start
                print(
                    f"[rollout] +{written:3d} {rec['id']:14s} tok={rec['total_tokens']:4d} "
                    f"(comp={rec['completion_tokens']:4d}, {rec['elapsed_s']:5.1f}s) | "
                    f"cum={total_tokens:7,d}/{args.target_tokens:,d} ({el/60:.1f}m)",
                    flush=True,
                )
        for f in futs:
            f.cancel()
    print(f"[rollout] DONE total={total_tokens:,d} tokens in {(time.perf_counter()-t_start)/60:.1f} min -> {out_path}", flush=True)


def run_fisher(args: argparse.Namespace) -> None:
    model_id = _get_model_id(args.base_url)
    ctrl_path = Path(args.ctrl_path)
    raw_out = Path(args.raw_out)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    if raw_out.exists():
        raw_out.unlink()

    # Build one fixed ~512-token multi-domain probe text (code + math + prose)
    probe_text = (
        "You are an expert systems engineer and mathematician.\n"
        "1) Prove that for a smooth log-likelihood, the expected KL divergence under isotropic Gaussian "
        "perturbation eps ~ N(0, sigma^2 I) satisfies E[KL(p(h) || p(h + eps))] = (sigma^2 / 2) * tr(F_h) + O(sigma^4).\n"
        "2) Implement a lock-free ring buffer in C++20:\n"
        "```cpp\n"
        "template <typename T, size_t N>\n"
        "struct SpscQueue {\n"
        "  alignas(64) std::atomic<size_t> head{0};\n"
        "  alignas(64) std::atomic<size_t> tail{0};\n"
        "  T buf[N];\n"
        "  bool push(const T& v) {\n"
        "    size_t t = tail.load(std::memory_order_relaxed);\n"
        "    size_t n = (t + 1) & (N - 1);\n"
        "    if (n == head.load(std::memory_order_acquire)) return false;\n"
        "    buf[t] = v;\n"
        "    tail.store(n, std::memory_order_release);\n"
        "    return true;\n"
        "  }\n"
        "};\n"
        "```\n"
        "3) Summarize the memory bandwidth hierarchy of LPDDR5X unified memory vs HBM3e for sparse Mixture-of-Experts "
        "decoding with 384 experts, top-8 routing, 128 KiB O_DIRECT NVMe paging, and dynamic speculative draft width. "
        "When 47 percent of experts fit in RAM and 53 percent stream over PCIe Gen4 NVMe, every extra 0.5 bits per weight "
        "trades quantization distortion against cache hit rate and DRAM traffic per decoded token.\n"
    )

    def _send(req_id: str, layer: int, seed: int) -> None:
        ctrl_path.write_text(
            json.dumps({
                "id": req_id,
                "layer": layer,
                "sigma": args.sigma,
                "seed": seed,
                "out": str(args.container_raw_out or raw_out),
            }),
            encoding="utf-8",
        )
        _http_post(
            f"{args.base_url}/v1/completions",
            {
                "model": model_id,
                "prompt": probe_text,
                "max_tokens": 1,
                "temperature": 0.0,
            },
            timeout=120.0,
        )

    t0 = time.perf_counter()
    print(f"[fisher] Running clean baseline + {args.num_layers} layers x {args.draws} draws (sigma={args.sigma})...", flush=True)
    _send("clean_0", -1, 0)
    for L in range(args.num_layers):
        for d in range(args.draws):
            _send(f"L{L:02d}_d{d}", L, 10000 + d * 7919)
        if (L + 1) % 8 == 0 or L == args.num_layers - 1:
            print(f"  [fisher] done L00..L{L:02d} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if ctrl_path.exists():
        ctrl_path.unlink()

    # Aggregate results
    by_l: dict[int, list[dict[str, Any]]] = {}
    with raw_out.open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("layer", -1) >= 0 and "tr_F_est" in r:
                by_l.setdefault(int(r["layer"]), []).append(r)

    summary_layers = {}
    vals = []
    for L in range(args.num_layers):
        rs = by_l.get(L, [])
        tr_mean = sum(x["tr_F_est"] for x in rs) / max(1, len(rs))
        kl_mean = sum(x["kl_mean"] for x in rs) / max(1, len(rs))
        summary_layers[str(L)] = {"tr_F": tr_mean, "kl_mean": kl_mean, "draws": len(rs)}
        vals.append(tr_mean)
    med = sorted(vals)[len(vals) // 2] if vals else 1.0
    for L in range(args.num_layers):
        summary_layers[str(L)]["alpha_rel"] = summary_layers[str(L)]["tr_F"] / max(med, 1e-12)

    out_json = Path(args.out)
    out_json.write_text(
        json.dumps(
            {"sigma": args.sigma, "draws": args.draws, "median_tr_F": med, "layers": summary_layers},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[fisher] DONE in {time.perf_counter()-t0:.1f}s -> {out_json}", flush=True)
    top10 = sorted(range(args.num_layers), key=lambda x: summary_layers[str(x)]["tr_F"], reverse=True)[:10]
    bot10 = sorted(range(args.num_layers), key=lambda x: summary_layers[str(x)]["tr_F"])[:10]
    print("  Top-10 highest Fisher layers:", [(L, round(summary_layers[str(L)]["alpha_rel"], 2)) for L in top10], flush=True)
    print("  Bot-10 lowest  Fisher layers:", [(L, round(summary_layers[str(L)]["alpha_rel"], 2)) for L in bot10], flush=True)


def run_replay(args: argparse.Namespace) -> None:
    model_id = _get_model_id(args.base_url)
    docs = [json.loads(line) for line in Path(args.rollouts).read_text(encoding="utf-8").splitlines() if line.strip()]
    trace_dir = Path(args.trace_dir) if args.trace_dir else None
    calib_dir = Path(args.calib_dir) if args.calib_dir else None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "ARM").write_text("1", encoding="utf-8")
    if calib_dir is not None:
        calib_dir.mkdir(parents=True, exist_ok=True)

    # Reserve last 10% of each domain for heldout eval, first 90% for calib
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for d in docs:
        by_dom.setdefault(d.get("domain", "mixed"), []).append(d)

    t0 = time.perf_counter()
    tot_tok = 0
    done_n = 0
    try:
        for dom, dlist in by_dom.items():
            n_hold = max(1, len(dlist) // 10)
            for idx, rec in enumerate(dlist):
                split = "heldout" if idx >= (len(dlist) - n_hold) else "calib"
                # Only capture calib/heldout activations on up to max_calib_docs per domain to bound NVMe
                if calib_dir is not None:
                    if split == "heldout" or idx < args.max_calib_docs_per_domain:
                        (calib_dir / "ACTIVE").write_text(f"{dom}/{split}/{rec['id']}", encoding="utf-8")
                    elif (calib_dir / "ACTIVE").exists():
                        (calib_dir / "ACTIVE").unlink()
                resp = _http_post(
                    f"{args.base_url}/v1/completions",
                    {
                        "model": model_id,
                        "prompt": rec["text"],
                        "max_tokens": 1,
                        "temperature": 0.0,
                    },
                    timeout=180.0,
                )
                pt = int((resp.get("usage") or {}).get("prompt_tokens", 0))
                tot_tok += pt
                done_n += 1
                if done_n % 10 == 0 or done_n == len(docs):
                    el = time.perf_counter() - t0
                    print(
                        f"[replay] {done_n:3d}/{len(docs)} dom={dom:5s} split={split:7s} "
                        f"cum_tok={tot_tok:7,d} ({tot_tok/max(el,1e-3):.0f} tok/s)",
                        flush=True,
                    )
    finally:
        if trace_dir is not None and (trace_dir / "ARM").exists():
            (trace_dir / "ARM").unlink()
        if calib_dir is not None and (calib_dir / "ACTIVE").exists():
            (calib_dir / "ACTIVE").unlink()
    print(f"[replay] DONE {done_n} docs, {tot_tok:,d} tokens in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rollout", "fisher", "replay"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="./v53_rollouts.jsonl")
    ap.add_argument("--target-tokens", type=int, default=120000)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    # Fisher args
    ap.add_argument("--ctrl-path", default="./fisher_ctrl.json")
    ap.add_argument("--raw-out", default="./fisher_raw.jsonl")
    ap.add_argument("--container-raw-out", default="/lex4_work/fisher_raw.jsonl")
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--num-layers", type=int, default=40)
    # Replay args
    ap.add_argument("--rollouts", default="./v53_rollouts.jsonl")
    ap.add_argument("--trace-dir", default="./v53_trace")
    ap.add_argument("--calib-dir", default="./v54_calib")
    ap.add_argument("--max-calib-docs-per-domain", type=int, default=12)
    args = ap.parse_args()

    if args.mode == "rollout":
        run_rollout(args)
    elif args.mode == "fisher":
        run_fisher(args)
    elif args.mode == "replay":
        run_replay(args)


if __name__ == "__main__":
    main()
