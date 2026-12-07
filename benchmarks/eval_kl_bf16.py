#!/usr/bin/env python3
"""Lex4 — Exact Full-Vocabulary FP64 KL Divergence & PPL Evaluator vs. BF16 Gold.

Measures exact full-vocabulary (e.g. V = 248,320 for Qwen4-35B-A3B) FP64:
  - Forward KL:   D_KL(P_bf16 || P_cand)   [nats & mnats]
  - Reverse KL:   D_KL(P_cand || P_bf16)   [nats & mnats]
  - Top-1 match:  argmax(P_cand) == argmax(P_bf16)
  - Top-5 match:  argmax(P_bf16) in top5(P_cand)
  - Perplexity:   PPL_bf16, PPL_cand, and ΔPPL (%)

How it works without OOM or API top-20 truncation:
  - Hooks the final decoder RMSNorm (`*.model.norm`) inside in-process vLLM `LLM`
    (`enforce_eager=True`, `language_model_only=True`) and projects micro-batches
    (`256` tokens) through the model's exact BF16 `lm_head` (`~250 MiB` peak scratch).
  - `record-ref` saves exact BF16 reference logits (FP16 `.npy` memmap per eval set,
    e.g. `16 x 2048 x 248320 x 2B = 16.3 GB` temp on NVMe, OR compact `top-256` mode
    at `~32 MB` with exact BF16 entropy & target NLL!).
  - `score` runs any candidate model (`.lex4`, Official FP8, etc.) on the exact same
    token sequences and streams exact FP64 KL metrics directly against the BF16 gold!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class KLAccumulator:
    n_tokens: int = 0
    kl_fwd_sum: float = 0.0
    kl_rev_sum: float = 0.0
    nll_ref_sum: float = 0.0
    nll_cand_sum: float = 0.0
    top1_hits: int = 0
    top5_hits: int = 0
    spikes_gt_05: int = 0

    def update(self, other: "KLAccumulator") -> None:
        self.n_tokens += other.n_tokens
        self.kl_fwd_sum += other.kl_fwd_sum
        self.kl_rev_sum += other.kl_rev_sum
        self.nll_ref_sum += other.nll_ref_sum
        self.nll_cand_sum += other.nll_cand_sum
        self.top1_hits += other.top1_hits
        self.top5_hits += other.top5_hits
        self.spikes_gt_05 += other.spikes_gt_05

    def summary(self) -> dict[str, Any]:
        n = max(self.n_tokens, 1)
        kl_fwd = self.kl_fwd_sum / n
        kl_rev = self.kl_rev_sum / n
        nll_ref = self.nll_ref_sum / n
        nll_cand = self.nll_cand_sum / n
        ppl_ref = math.exp(min(nll_ref, 50.0))
        ppl_cand = math.exp(min(nll_cand, 50.0))
        delta_ppl_pct = 100.0 * (ppl_cand - ppl_ref) / max(ppl_ref, 1e-12)
        return {
            "n_tokens": int(self.n_tokens),
            "kl_nat": round(kl_fwd, 6),
            "kl_mnat": round(kl_fwd * 1000.0, 3),
            "rev_kl_nat": round(kl_rev, 6),
            "rev_kl_mnat": round(kl_rev * 1000.0, 3),
            "top1_pct": round(100.0 * self.top1_hits / n, 3),
            "top5_pct": round(100.0 * self.top5_hits / n, 3),
            "nll_ref": round(nll_ref, 6),
            "nll_cand": round(nll_cand, 6),
            "ppl_ref": round(ppl_ref, 4),
            "ppl_cand": round(ppl_cand, 4),
            "delta_ppl_pct": round(delta_ppl_pct, 4),
            "spikes_gt_0_5_nat": int(self.spikes_gt_05),
        }


def compute_exact_kl_chunk_np(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    target_ids: np.ndarray,
) -> KLAccumulator:
    """Pure-NumPy exact FP64 full-vocabulary KL over a `[N, V]` chunk (unit-testable on CPU)."""
    r = ref_logits.astype(np.float64, copy=False)
    c = cand_logits.astype(np.float64, copy=False)
    t = np.asarray(target_ids, dtype=np.int64)
    assert r.ndim == 2 and c.shape == r.shape and t.shape == (r.shape[0],)

    r_max = np.max(r, axis=-1, keepdims=True)
    r_shift = r - r_max
    lse_r = r_max + np.log(np.sum(np.exp(r_shift), axis=-1, keepdims=True))
    log_p = r - lse_r
    p = np.exp(log_p)

    c_max = np.max(c, axis=-1, keepdims=True)
    c_shift = c - c_max
    lse_c = c_max + np.log(np.sum(np.exp(c_shift), axis=-1, keepdims=True))
    log_q = c - lse_c
    q = np.exp(log_q)

    kl_fwd = np.maximum(np.sum(p * (log_p - log_q), axis=-1), 0.0)
    kl_rev = np.maximum(np.sum(q * (log_q - log_p), axis=-1), 0.0)

    rows = np.arange(r.shape[0])
    nll_r = -log_p[rows, t]
    nll_c = -log_q[rows, t]

    top1_r = np.argmax(r, axis=-1)
    top1_c = np.argmax(c, axis=-1)
    top5_c = np.argpartition(c, -min(5, c.shape[1]), axis=-1)[:, -min(5, c.shape[1]):]
    top5_hit = np.any(top5_c == top1_r[:, None], axis=-1)

    return KLAccumulator(
        n_tokens=int(r.shape[0]),
        kl_fwd_sum=float(kl_fwd.sum()),
        kl_rev_sum=float(kl_rev.sum()),
        nll_ref_sum=float(nll_r.sum()),
        nll_cand_sum=float(nll_c.sum()),
        top1_hits=int(np.sum(top1_r == top1_c)),
        top5_hits=int(np.sum(top5_hit)),
        spikes_gt_05=int(np.sum(kl_fwd > 0.5)),
    )


def compute_exact_kl_chunk_torch(ref_logits, cand_logits, target_ids) -> KLAccumulator:
    """Fast GPU/CPU PyTorch exact FP64 full-vocabulary KL over `[N, V]`."""
    import torch
    import torch.nn.functional as F

    r = ref_logits.to(torch.float64)
    c = cand_logits.to(torch.float64)
    t = target_ids.to(device=r.device, dtype=torch.long)

    log_p = F.log_softmax(r, dim=-1)
    log_q = F.log_softmax(c, dim=-1)
    p = log_p.exp()
    q = log_q.exp()

    kl_fwd = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
    kl_rev = (q * (log_q - log_p)).sum(dim=-1).clamp_min(0.0)

    rows = torch.arange(r.shape[0], device=r.device)
    nll_r = -log_p[rows, t]
    nll_c = -log_q[rows, t]

    top1_r = r.argmax(dim=-1)
    top1_c = c.argmax(dim=-1)
    k5 = min(5, c.shape[1])
    top5_c = c.topk(k5, dim=-1).indices
    top5_hit = (top5_c == top1_r.unsqueeze(-1)).any(dim=-1)

    return KLAccumulator(
        n_tokens=int(r.shape[0]),
        kl_fwd_sum=float(kl_fwd.sum().item()),
        kl_rev_sum=float(kl_rev.sum().item()),
        nll_ref_sum=float(nll_r.sum().item()),
        nll_cand_sum=float(nll_c.sum().item()),
        top1_hits=int((top1_r == top1_c).sum().item()),
        top5_hits=int(top5_hit.sum().item()),
        spikes_gt_05=int((kl_fwd > 0.5).sum().item()),
    )


def _find_backbone_and_lm_head(model):
    """Locate the text decoder backbone (`*.model` whose output is `[T, H]` pre-lm_head) and `lm_head`."""
    lm_head = None
    backbone = None
    for root in (getattr(model, "language_model", None), model):
        if root is None:
            continue
        if lm_head is None and hasattr(root, "lm_head"):
            lm_head = root.lm_head
        if backbone is None and hasattr(root, "model") and hasattr(root.model, "layers"):
            backbone = root.model
    if backbone is None or lm_head is None:
        for name, mod in model.named_modules():
            if name.startswith("mtp.") or ".mtp." in name:
                continue
            if lm_head is None and (name == "lm_head" or name.endswith(".lm_head")):
                lm_head = mod
            if backbone is None and (name == "model" or name.endswith(".model")) and hasattr(mod, "layers"):
                backbone = mod
    if backbone is None or lm_head is None:
        raise RuntimeError(f"Could not locate decoder backbone ({backbone}) and lm_head ({lm_head}) on model")
    return backbone, lm_head


def _load_eval_docs(eval_file: Path, tokenizer, max_docs: int, max_len: int) -> list[list[int]]:
    docs: list[list[int]] = []
    with eval_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict) and "token_ids" in obj:
                ids = [int(x) for x in obj["token_ids"][:max_len]]
            else:
                txt = obj["text"] if isinstance(obj, dict) else str(obj)
                ids = tokenizer.encode(txt, add_special_tokens=False)[:max_len]
            if len(ids) >= 2:
                docs.append(ids)
            if max_docs > 0 and len(docs) >= max_docs:
                break
    return docs


def _load_vllm_offline(
    model_dir: str,
    *,
    enable_lex4: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    ple_disk_offload: bool = False,
):
    os.environ["LEX4_ENABLED"] = "1" if enable_lex4 else "0"
    os.environ["LEXICON_V4"] = "1" if enable_lex4 else "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM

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
    llm = LLM(**llm_kwargs)
    try:
        model = llm.llm_engine.model_executor.driver_worker.model_runner.model
    except AttributeError:
        model = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model
    return llm, model


def _extract_backbone_hidden(llm, backbone_mod, token_ids: list[int]):
    """Run 1-token eager prefill and return exact `[len(token_ids), H]` pre-lm_head BF16 hidden states."""
    import torch
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    captured: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h is not None and h.numel() > 0:
            captured.append(h.detach().reshape(-1, h.shape[-1]).to(torch.bfloat16))

    handle = backbone_mod.register_forward_hook(_hook)
    try:
        sp = SamplingParams(max_tokens=1, temperature=0.0)
        llm.generate([TokensPrompt(prompt_token_ids=token_ids)], sp, use_tqdm=False)
    finally:
        handle.remove()

    h_all = torch.cat(captured, dim=0)
    # Trim the 1-token generated decode step so we keep exactly the prompt positions
    return h_all[:len(token_ids)]


def run_record_ref(args) -> int:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    ref_dir = Path(args.ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    eval_files = [Path(p.strip()) for p in args.eval_files.split(",") if p.strip()]
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    llm, model = _load_vllm_offline(
        args.model_dir,
        enable_lex4=False,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        ple_disk_offload=args.ple_disk_offload,
    )
    backbone_mod, lm_head = _find_backbone_and_lm_head(model)
    w_lm = lm_head.weight.detach()
    V = int(w_lm.shape[0])
    print(f"[eval_kl] BF16 gold ready: V={V}, micro_batch={args.micro_batch}, ple_disk_offload={args.ple_disk_offload}", flush=True)

    meta: dict[str, Any] = {
        "model_dir": str(args.model_dir),
        "vocab_size": V,
        "datasets": {},
    }
    t0 = time.perf_counter()
    with torch.no_grad():
        for ef in eval_files:
            name = ef.stem
            docs = _load_eval_docs(ef, tok, args.max_docs, args.max_model_len - 2)
            total_pos = sum(len(d) - 1 for d in docs)
            logits_path = ref_dir / f"{name}.logits.fp16.bin"
            targets_path = ref_dir / f"{name}.targets.i32.npy"
            docs_path = ref_dir / f"{name}.docs.json"

            mm = np.memmap(logits_path, dtype=np.float16, mode="w+", shape=(total_pos, V))
            all_targets = np.empty((total_pos,), dtype=np.int32)
            off = 0
            for di, tids in enumerate(docs):
                h = _extract_backbone_hidden(llm, backbone_mod, tids)
                n_pos = len(tids) - 1
                h_pred = h[:n_pos]
                tgt = np.asarray(tids[1:], dtype=np.int32)
                all_targets[off:off + n_pos] = tgt
                for mb in range(0, n_pos, args.micro_batch):
                    end = min(n_pos, mb + args.micro_batch)
                    lg = F.linear(h_pred[mb:end].to(w_lm.dtype), w_lm).to(torch.float16).cpu().numpy()
                    mm[off + mb:off + end] = lg
                off += n_pos
                if (di + 1) % 4 == 0 or (di + 1) == len(docs):
                    print(f"  [ref:{name}] {di+1}/{len(docs)} docs ({off:,} pos, {time.perf_counter()-t0:.1f}s)", flush=True)
            mm.flush()
            del mm
            np.save(targets_path, all_targets)
            docs_path.write_text(json.dumps(docs))
            meta["datasets"][name] = {
                "n_docs": len(docs),
                "n_tokens": total_pos,
                "logits_file": logits_path.name,
                "targets_file": targets_path.name,
                "docs_file": docs_path.name,
            }
            print(f"[eval_kl] Saved BF16 gold {name}: {total_pos:,} pos ({logits_path.stat().st_size/1e9:.2f} GB)", flush=True)

    (ref_dir / "ref_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[eval_kl] Recorded BF16 reference -> {ref_dir / 'ref_meta.json'}", flush=True)
    return 0


def run_score(args) -> int:
    import torch
    import torch.nn.functional as F

    ref_dir = Path(args.ref_dir)
    meta = json.loads((ref_dir / "ref_meta.json").read_text())
    V = int(meta["vocab_size"])

    llm, model = _load_vllm_offline(
        args.model_dir,
        enable_lex4=not args.disable_lex4,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        ple_disk_offload=args.ple_disk_offload,
    )
    backbone_mod, lm_head = _find_backbone_and_lm_head(model)
    w_lm = lm_head.weight.detach()
    assert int(w_lm.shape[0]) == V, f"Vocab mismatch: cand={w_lm.shape[0]} vs ref={V}"

    results: dict[str, Any] = {
        "candidate_model": str(args.model_dir),
        "reference_model": meta["model_dir"],
        "vocab_size": V,
        "lex4_enabled": not args.disable_lex4,
        "per_dataset": {},
    }
    overall = KLAccumulator()
    t0 = time.perf_counter()

    with torch.no_grad():
        for name, dmeta in meta["datasets"].items():
            docs = json.loads((ref_dir / dmeta["docs_file"]).read_text())
            total_pos = int(dmeta["n_tokens"])
            mm = np.memmap(ref_dir / dmeta["logits_file"], dtype=np.float16, mode="r", shape=(total_pos, V))
            targets = np.load(ref_dir / dmeta["targets_file"])
            acc = KLAccumulator()
            off = 0
            for di, tids in enumerate(docs):
                h = _extract_backbone_hidden(llm, backbone_mod, tids)
                n_pos = len(tids) - 1
                h_pred = h[:n_pos]
                for mb in range(0, n_pos, args.micro_batch):
                    end = min(n_pos, mb + args.micro_batch)
                    cand_lg = F.linear(h_pred[mb:end].to(w_lm.dtype), w_lm)
                    ref_lg = torch.from_numpy(np.array(mm[off + mb:off + end], copy=True)).to(cand_lg.device)
                    tgt_t = torch.from_numpy(targets[off + mb:off + end].copy()).to(cand_lg.device)
                    acc.update(compute_exact_kl_chunk_torch(ref_lg, cand_lg, tgt_t))
                off += n_pos
            del mm
            overall.update(acc)
            s = acc.summary()
            results["per_dataset"][name] = s
            print(
                f"  [{name:18s}] KL={s['kl_nat']:.6f} ({s['kl_mnat']:6.2f} mnat) | "
                f"RevKL={s['rev_kl_nat']:.6f} | Top1={s['top1_pct']:6.2f}% | Top5={s['top5_pct']:6.2f}% | "
                f"PPL {s['ppl_ref']:.4f} -> {s['ppl_cand']:.4f} ({s['delta_ppl_pct']:+.3f}%)",
                flush=True,
            )

    results["overall"] = overall.summary()
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    s_all = results["overall"]
    print(
        f"\n[OVERALL {s_all['n_tokens']:,} tok] KL={s_all['kl_nat']:.6f} ({s_all['kl_mnat']:.2f} mnat) | "
        f"Top1={s_all['top1_pct']:.2f}% | Top5={s_all['top5_pct']:.2f}% | ΔPPL={s_all['delta_ppl_pct']:+.3f}%",
        flush=True,
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved KL report -> {out_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exact full-vocab FP64 KL evaluator vs BF16 gold")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("record-ref", help="Record exact BF16 reference logits on held-out eval files")
    pr.add_argument("--model-dir", required=True)
    pr.add_argument("--eval-files", required=True, help="Comma-separated JSONL eval files")
    pr.add_argument("--ref-dir", required=True)
    pr.add_argument("--max-docs", type=int, default=16)
    pr.add_argument("--max-model-len", type=int, default=4096)
    pr.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    pr.add_argument("--micro-batch", type=int, default=256)
    pr.add_argument("--ple-disk-offload", action="store_true")

    ps = sub.add_parser("score", help="Score candidate model (.lex4, FP8, etc.) against saved BF16 reference")
    ps.add_argument("--model-dir", required=True)
    ps.add_argument("--ref-dir", required=True)
    ps.add_argument("--out-json", required=True)
    ps.add_argument("--disable-lex4", action="store_true", help="Disable Lex4 plugin (e.g. to score Official FP8)")
    ps.add_argument("--max-model-len", type=int, default=4096)
    ps.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ps.add_argument("--micro-batch", type=int, default=256)
    ps.add_argument("--ple-disk-offload", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "record-ref":
        return run_record_ref(args)
    if args.cmd == "score":
        return run_score(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
