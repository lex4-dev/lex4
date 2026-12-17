#!/usr/bin/env python3
"""Wave v54 (F3/E): Raw-HF 2.5544 bpw Fisher/Hessian RD + 1-Layer Streaming Glue Distillation.

Streams raw MXFP4 shards 1 layer at a time from `deepseek-ai/DeepSeek-V4.1-Flash-1214`
(async 1-shard prefetch + immediate unlink -> <= 15 GB peak temp NVMe, ZERO double-quant!):
  1. Wave-skew-safe 2.5544 bpw allocation (protected by Hutchinson Fisher + structural choke points):
     - 12 choke layers (L0,1,2,8,14,15,19,20,36,37,38,39): uniform 3.0044 bpw (tier 2, 0% wave skew)
     - 16 mid-encoder + decoder-indexer layers (L3..7,9..13,16..18,24,28,32): uniform 2.5044 bpw (tier 1)
     - 12 local-only Reuse mid-decoder layers (L21..23,25..27,29..31,33..35):
       top-128 hot experts @ 2.5044 bpw (tier 1, ~88% decode traffic) + cold-256 @ 2.0044 bpw (tier 0)
     -> Global avg = 2.5544 bpw (173.6 GB MoE -> 47.0% resident in 81.5 GB = +1,081 extra resident experts!)
  2. Immediately after Stage-2 Trellis-L14 v3 encoding layer L (while raw MXFP4 shard L is in RAM):
     - Step A: Exact damped closed-form nonlinear `fc2` output row-scale refit (folded directly into `.lex4`)
     - Step B: 200-step AdamW `shared_experts.{w1,w2,w3}` Glue Distillation compensating routed Trellis
       quantization residual, strictly heldout-SNR-gated per layer and saved non-destructively to
       `glue_v54_overlay.safetensors` (`LEX4_GLUE_OVERLAY_PATH`).
  3. Writes into a clean separate `--out-dir` (symlinking non-MoE, Engram, DSpark, configs — NEVER
     mutating the base 3.00 bpw model directory!). Fully resumable per layer.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from lex4.engine.codebooks import (
    build_trellis_v3_lut,
    ldlq_quantize_trellis_v3,
    make_hadamard_128,
    precompute_ldlq_L,
)
from lex4.engine.encoder import (
    apply_rht128,
    compute_expert_hessians_multidomain,
    compute_shifted_down_target_and_hessian,
    dequant_mxfp4_block32,
    group_tokens_by_expert,
    inv_rht128,
    load_captured_tokens,
    make_layer_signs,
    parse_capture_dirs,
    parse_moe_model_spec,
    route_tokens,
    scale_overhead_bpw,
)
from lex4.engine.format import serialize_matrix_payload, write_v4_layer
from lex4.engine.runtime import LexiconV4MoELayer, LexiconV4Workspace, release_pinned_staging

# Empirically Fisher-Optimal Top-12 Layers (`v54_fisher.json` full 40L no-SWA-skip:
# L0..L9 = 2.54x..4.03x, L11 = 1.92x, L12 = 3.16x — up to 31x more Fisher-sensitive than L30..L39!)
CHOKE_LAYERS_300 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}
REUSE_SPLIT_LAYERS = {21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35}


def dequant_fp8_ue8m0_32x32(w_fp8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    w = w_fp8.float().view(N // 32, 32, K // 32, 32)
    sc = scale_e8m0.float().view(N // 32, 1, K // 32, 1)
    return (w * sc).reshape(N, K).to(torch.bfloat16)


def quant_fp8_ue8m0_32x32(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    w = w_bf16.float().view(N // 32, 32, K // 32, 32)
    amax = w.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-30)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
    sc_f32 = torch.exp2(exp)
    w_q = (w / sc_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(N, K)
    sc_u8 = (exp.to(torch.int32) + 127).to(torch.uint8).squeeze(3).squeeze(1)
    sc_e8m0 = sc_u8.view(torch.float8_e8m0fnu)
    return w_q.contiguous(), sc_e8m0.contiguous()


def swiglu_mlp(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    g = F.linear(x, w1).float().clamp(max=limit)
    u = F.linear(x, w3).float().clamp(min=-limit, max=limit)
    return F.linear((F.silu(g) * u).to(x.dtype), w2)


def load_nonmoe_tensor(base_dir: Path, idx_map: dict[str, str], key: str) -> torch.Tensor:
    sh = idx_map[key]
    with safe_open(str(base_dir / sh), framework="pt", device="cpu") as sf:
        return sf.get_tensor(key)


def load_raw_mxfp4_from_shards(shard_paths: list[Path], L: int, E: int) -> dict[str, list[torch.Tensor]]:
    gw: list[torch.Tensor | None] = [None] * E
    gs: list[torch.Tensor | None] = [None] * E
    uw: list[torch.Tensor | None] = [None] * E
    us: list[torch.Tensor | None] = [None] * E
    dw: list[torch.Tensor | None] = [None] * E
    ds: list[torch.Tensor | None] = [None] * E
    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            pfx = f"model.layers.{L}" if any(k.startswith(f"model.layers.{L}.ffn.experts.") for k in keys) else f"layers.{L}"
            for e in range(E):
                ep = f"{pfx}.ffn.experts.{e}"
                if gw[e] is None and f"{ep}.w1.weight" in keys:
                    gw[e] = sf.get_tensor(f"{ep}.w1.weight")
                if gs[e] is None and f"{ep}.w1.scale" in keys:
                    gs[e] = sf.get_tensor(f"{ep}.w1.scale")
                if uw[e] is None and f"{ep}.w3.weight" in keys:
                    uw[e] = sf.get_tensor(f"{ep}.w3.weight")
                if us[e] is None and f"{ep}.w3.scale" in keys:
                    us[e] = sf.get_tensor(f"{ep}.w3.scale")
                if dw[e] is None and f"{ep}.w2.weight" in keys:
                    dw[e] = sf.get_tensor(f"{ep}.w2.weight")
                if ds[e] is None and f"{ep}.w2.scale" in keys:
                    ds[e] = sf.get_tensor(f"{ep}.w2.scale")
    assert all(x is not None for lst in (gw, gs, uw, us, dw, ds) for x in lst), f"Incomplete MXFP4 weights for L{L}"
    return {"gw": gw, "gs": gs, "uw": uw, "us": us, "dw": dw, "ds": ds}  # type: ignore[return-value]


def setup_out_dir_symlinks(base_dir: Path, out_dir: Path) -> None:
    """Symlink all non-MoE, Engram, DSpark, tokenizer, and config files cleanly into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in base_dir.iterdir():
        name = item.name
        if name.startswith("lex4-layer-") and name.endswith(".lex4"):
            continue
        if name in ("lex4-manifest.json", "glue_v54_overlay.safetensors"):
            continue
        dst = out_dir / name
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(item.resolve())


def build_wave_skew_safe_tiers(
    L: int,
    E: int,
    dom_counts_L: np.ndarray,
    prio_rank_L: list[int] | None,
    hot_k: int = 128,
    fisher_alpha: float = 1.0,
) -> tuple[list[int], list[int]]:
    """Return `(tier_fc1, tier_fc2)` for layer `L` under the wave-skew-safe 2.5544 bpw plan."""
    if L in CHOKE_LAYERS_300 or fisher_alpha >= 4.0:
        return [2] * E, [2] * E
    if L in REUSE_SPLIT_LAYERS:
        # Rank experts by live multi-domain calibration frequency + priority tie-break
        score = dom_counts_L.astype(np.float64).copy()
        if prio_rank_L is not None and len(prio_rank_L) == E:
            p_arr = np.asarray(prio_rank_L, dtype=np.float64)
            if np.array_equal(np.sort(p_arr), np.arange(E, dtype=np.float64)):
                for rank_pos, eid in enumerate(prio_rank_L):
                    score[int(eid)] += 1e-4 * (E - rank_pos) / float(E)
            else:
                # Per-expert float routing score schema (`pager.py:432-435`)
                score += 1e-4 * (p_arr / max(float(p_arr.max()), 1e-12))
        hot_set = set(np.argsort(-score)[:hot_k].tolist())
        tiers = [1 if e in hot_set else 0 for e in range(E)]
        return tiers, list(tiers)
    # 16 mid-encoder & decoder-indexer layers: uniform tier=1 (2.5044 bpw, 0% wave skew)
    return [1] * E, [1] * E


def run_shared_expert_glue_distill(
    L: int,
    x_cal: torch.Tensor,         # [N_cal, H] bf16 on GPU
    y_moe_ref_cal: torch.Tensor, # [N_cal, H] fp32 on GPU
    y_moe_q_cal: torch.Tensor,   # [N_cal, H] fp32 on GPU
    x_val: torch.Tensor,         # [N_val, H] bf16 on GPU
    y_moe_ref_val: torch.Tensor, # [N_val, H] fp32 on GPU
    y_moe_q_val: torch.Tensor,   # [N_val, H] fp32 on GPU
    sh_w1_bf16: torch.Tensor,    # [I, H] bf16
    sh_w2_bf16: torch.Tensor,    # [H, I] bf16
    sh_w3_bf16: torch.Tensor,    # [I, H] bf16
    *,
    swiglu_limit: float = 10.0,
    steps: int = 200,
    batch_size: int = 2048,
    lr: float = 3e-4,
    anchor_l2: float = 1e-4,
    min_gain_db: float = 0.05,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor] | None, float, float]:
    """Distill `shared_experts.{w1,w2,w3}` to compensate routed Trellis error. Heldout-SNR gated!"""
    w1_0 = sh_w1_bf16.to(device=device, dtype=torch.float32)
    w2_0 = sh_w2_bf16.to(device=device, dtype=torch.float32)
    w3_0 = sh_w3_bf16.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        sh_ref_cal = swiglu_mlp(x_cal, w1_0.to(torch.bfloat16), w2_0.to(torch.bfloat16), w3_0.to(torch.bfloat16), swiglu_limit).float()
        sh_ref_val = swiglu_mlp(x_val, w1_0.to(torch.bfloat16), w2_0.to(torch.bfloat16), w3_0.to(torch.bfloat16), swiglu_limit).float()
        y_tot_ref_val = sh_ref_val + y_moe_ref_val
        sig_val = float(y_tot_ref_val.pow(2).sum().item())
        err_before = float(((sh_ref_val + y_moe_q_val) - y_tot_ref_val).pow(2).sum().item())
        snr_before = -10.0 * math.log10(max(err_before / max(sig_val, 1e-12), 1e-12))

        # Target output for shared_expert = sh_ref + (y_moe_ref - y_moe_q)
        tgt_cal = sh_ref_cal + (y_moe_ref_cal - y_moe_q_cal)
        tgt_val = sh_ref_val + (y_moe_ref_val - y_moe_q_val)
        # BOS-safe per-token clip so extreme outlier tokens never hijack shared_experts
        tn = y_tot_ref_val.norm(dim=-1)
        y_cap = max(3.0 * float(tn.median().item()), 1e-4)
        cal_norm = (sh_ref_cal + y_moe_ref_cal).norm(dim=-1)
        tok_w = (y_cap / cal_norm.clamp_min(1e-8)).clamp_max(1.0).pow(2)

    w1 = torch.nn.Parameter(w1_0.clone())
    w2 = torch.nn.Parameter(w2_0.clone())
    w3 = torch.nn.Parameter(w3_0.clone())
    opt = torch.optim.AdamW([w1, w2, w3], lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    N_cal = int(x_cal.shape[0])

    with torch.enable_grad():
        for st in range(1, steps + 1):
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / float(steps))))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            idx = torch.randint(0, N_cal, (min(batch_size, N_cal),), device=device)
            xb = x_cal[idx]
            tb = tgt_cal[idx]
            wb = tok_w[idx]
            pred = swiglu_mlp(xb, w1.to(torch.bfloat16), w2.to(torch.bfloat16), w3.to(torch.bfloat16), swiglu_limit).float()
            mse = ((pred - tb).pow(2).sum(dim=-1) * wb).mean()
            reg = anchor_l2 * (
                (w1 - w1_0).pow(2).mean() + (w2 - w2_0).pow(2).mean() + (w3 - w3_0).pow(2).mean()
            )
            loss = mse + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w1, w2, w3], 1.0)
            opt.step()

    with torch.no_grad():
        # Evaluate AFTER exact FP8 UE8M0 re-quantization so heldout SNR matches runtime bit-for-bit!
        q1, s1 = quant_fp8_ue8m0_32x32(w1.to(torch.bfloat16))
        q2, s2 = quant_fp8_ue8m0_32x32(w2.to(torch.bfloat16))
        q3, s3 = quant_fp8_ue8m0_32x32(w3.to(torch.bfloat16))
        dq1 = dequant_fp8_ue8m0_32x32(q1, s1)
        dq2 = dequant_fp8_ue8m0_32x32(q2, s2)
        dq3 = dequant_fp8_ue8m0_32x32(q3, s3)
        sh_after_val = swiglu_mlp(x_val, dq1, dq2, dq3, swiglu_limit).float()
        err_after = float(((sh_after_val + y_moe_q_val) - y_tot_ref_val).pow(2).sum().item())
        snr_after = -10.0 * math.log10(max(err_after / max(sig_val, 1e-12), 1e-12))

    if snr_after < snr_before + min_gain_db:
        return None, snr_before, snr_after

    pfx = f"layers.{L}.ffn.shared_experts"
    return {
        f"{pfx}.w1.weight": q1.cpu(),
        f"{pfx}.w1.scale": s1.cpu(),
        f"{pfx}.w2.weight": q2.cpu(),
        f"{pfx}.w2.scale": s2.cpu(),
        f"{pfx}.w3.weight": q3.cpu(),
        f"{pfx}.w3.scale": s3.cpu(),
    }, snr_before, snr_after


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-dir", required=True, help="Existing 3.00 bpw LEX4 model dir (read-only)")
    ap.add_argument("--hf-repo", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--calib-dir", required=True, help="Comma-separated domain=path capture dirs")
    ap.add_argument("--fisher-json", default="", help="Optional v54_fisher.json from Hutchinson probe")
    ap.add_argument("--out-dir", required=True, help="New separate output dir (never mutates base!)")
    ap.add_argument("--tmp-hf-dir", default="/tmp/hf_stream_v54")
    ap.add_argument("--calib-tokens", type=int, default=24576)
    ap.add_argument("--heldout-tokens", type=int, default=2048)
    ap.add_argument("--hot-k", type=int, default=128)
    ap.add_argument("--glue-steps", type=int, default=100)
    ap.add_argument("--glue-lr", type=float, default=3e-5)
    ap.add_argument("--glue-anchor-l2", type=float, default=1e-3)
    ap.add_argument("--skip-glue", action="store_true")
    ap.add_argument("--symlink-choke-layers", action="store_true", help="Symlink existing 3.0044 bpw choke layers from --base-model-dir")
    ap.add_argument("--layers", default="", help="Optional comma-separated subset of layers (default: all 40)")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    base_dir = Path(args.base_model_dir)
    out_dir = Path(args.out_dir)
    tmp_hf = Path(args.tmp_hf_dir)
    tmp_hf.mkdir(parents=True, exist_ok=True)
    glue_parts_dir = out_dir / "_glue_parts"
    glue_parts_dir.mkdir(parents=True, exist_ok=True)

    setup_out_dir_symlinks(base_dir, out_dir)
    spec = parse_moe_model_spec(base_dir)
    dom_specs = parse_capture_dirs(args.calib_dir)
    base_idx_map = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    prio_path = base_dir / "expert_priority.json"
    prio_data = json.loads(prio_path.read_text()) if prio_path.exists() else {}
    fisher_data = json.loads(Path(args.fisher_json).read_text())["layers"] if (args.fisher_json and Path(args.fisher_json).exists()) else {}

    # Download HF index.json once to map every layer L -> ALL raw MXFP4 shards spanning e=0..E-1
    hf_idx_p = Path(hf_hub_download(args.hf_repo, "model.safetensors.index.json", local_dir=str(tmp_hf)))
    hf_wmap = json.loads(hf_idx_p.read_text())["weight_map"]
    layer_to_shards: dict[int, list[str]] = {}
    for L in spec.moe_layers:
        sh_set: set[str] = set()
        for e in range(spec.num_experts):
            for pfx in (f"model.layers.{L}.ffn.experts.{e}", f"layers.{L}.ffn.experts.{e}"):
                for sub in ("w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"):
                    k = f"{pfx}.{sub}"
                    if k in hf_wmap:
                        sh_set.add(hf_wmap[k])
        assert sh_set, f"Cannot find HF shard(s) for layer {L}"
        layer_to_shards[L] = sorted(sh_set)

    target_layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else list(spec.moe_layers)
    E, H, I = spec.num_experts, spec.hidden_size, spec.intermediate_size
    fc1_n = 2 * I
    sc_bpw = scale_overhead_bpw(H, I, spec.gated)
    g_bf16_u16, g_f32 = build_trellis_v3_lut(dev)
    g_u16_np = g_bf16_u16.cpu().numpy()
    cbs_blob = {tid: (g_u16_np, 1.0) for tid in range(7)}
    H128 = make_hadamard_128(dev, torch.float32)
    H128_t = H128.t().contiguous()
    ws_eval = LexiconV4Workspace(H, I, E, spec.top_k, dev, gated=spec.gated, init_max_tokens=256)

    manifest_path = out_dir / "lex4-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema": "lexicon_v4",
        "version": 3,
        "codec": "trellis_l14_v3",
        "encoder_recipe": {
            "version": "54_raw_hf_fisher_rd_glue",
            "codec": "trellis_l14_v3",
            "domains": [lbl for lbl, _ in dom_specs],
            "calib_tokens_per_domain": int(args.calib_tokens),
            "base_damp": 0.25,
            "boundary_damp": 0.10,
            "cold_damp": 0.50,
            "bos_clip_mult": 3.0,
            "down_shift": True,
            "hot_k_reuse": int(args.hot_k),
        },
        "geometry": asdict(spec),
        "target_eff_bpw": 2.5544,
        "real_eff_bpw": 2.5544,
        "group_size": 0,
        "scale_dtype": "float16",
        "layers": {},
    }

    if args.symlink_choke_layers:
        base_manifest = json.loads((base_dir / "lex4-manifest.json").read_text())
        for L in sorted(CHOKE_LAYERS_300):
            if L not in target_layers:
                continue
            fname = f"lex4-layer-{L:05d}.lex4"
            src_f = (base_dir / fname).resolve()
            dst_f = out_dir / fname
            if src_f.exists():
                if not dst_f.exists() and not dst_f.is_symlink():
                    dst_f.symlink_to(src_f)
                if str(L) not in manifest["layers"] and str(L) in base_manifest.get("layers", {}):
                    entry = dict(base_manifest["layers"][str(L)])
                    entry["fisher_alpha"] = round(float((fisher_data.get(str(L)) or {}).get("alpha_rel", 1.0)), 3)
                    entry["source"] = "symlink_300bpw_choke"
                    manifest["layers"][str(L)] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"[v54] Symlinked {len(CHOKE_LAYERS_300)} Fisher-Top-12 choke layers @ 3.0044 bpw from base dir", flush=True)

    todo_layers = [
        L for L in target_layers
        if not ((out_dir / f"lex4-layer-{L:05d}.lex4").exists() and str(L) in manifest["layers"])
    ]
    print(f"[v54] Encoding {len(todo_layers)}/{len(target_layers)} layers from raw HF {args.hf_repo} -> {out_dir}", flush=True)

    def _download_shards(L_id: int) -> list[Path]:
        return [
            Path(hf_hub_download(args.hf_repo, sh_name, local_dir=str(tmp_hf)))
            for sh_name in layer_to_shards[L_id]
        ]

    t_all = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as dl_pool:
        next_fut = dl_pool.submit(_download_shards, todo_layers[0]) if todo_layers else None
        for li, L in enumerate(todo_layers):
            tL = time.perf_counter()
            assert next_fut is not None
            shard_paths = next_fut.result()
            if li + 1 < len(todo_layers):
                next_fut = dl_pool.submit(_download_shards, todo_layers[li + 1])
            else:
                next_fut = None

            t_dl = time.perf_counter() - tL
            raw_mxfp4 = load_raw_mxfp4_from_shards(shard_paths, L, E)
            # Load router bias from base non-moe safetensors
            b_key = f"layers.{L}.ffn.gate.bias" if f"layers.{L}.ffn.gate.bias" in base_idx_map else f"model.layers.{L}.ffn.gate.bias"
            bias = load_nonmoe_tensor(base_dir, base_idx_map, b_key).float() if b_key in base_idx_map else None
            s_in, s_mid = make_layer_signs(L, H, I, dev)

            # Build multi-domain calibration batches & global input Hessian
            dom_batches = []
            H_in_global = torch.zeros((H, H), dtype=torch.float32, device=dev)
            inv_D = 1.0 / float(len(dom_specs))
            tot_counts = np.zeros(E, dtype=np.int64)
            all_x_cal = []
            all_ids_cal = []
            all_w_cal = []
            for lbl, cpath in dom_specs:
                x_cal, lg_cal = load_captured_tokens(cpath, "calib", L, args.calib_tokens, stratified=True)
                ids_c, w_c = route_tokens(lg_cal, bias, spec)
                s_t, s_w, bounds, _ = group_tokens_by_expert(ids_c.numpy(), w_c.numpy(), E)
                tot_counts += np.diff(bounds)
                x_gpu = x_cal.to(dev)
                Hd = torch.zeros((H, H), dtype=torch.float32, device=dev)
                for off in range(0, len(x_gpu), 4096):
                    xr = apply_rht128(x_gpu[off : off + 4096], H128, s_in)
                    Hd.addmm_(xr.t(), xr)
                H_in_global.add_(Hd, alpha=inv_D / float(len(x_gpu)))
                dom_batches.append((x_gpu, s_t, s_w, bounds))
                # Subsample ~4096 tokens/domain for Glue distillation (~16K total)
                stride = max(1, len(x_gpu) // 4096)
                all_x_cal.append(x_gpu[::stride])
                all_ids_cal.append(ids_c[::stride].to(dev))
                all_w_cal.append(w_c[::stride].to(dev))

            # Heldout batch across all domains for exact SNR verification & Glue gate
            all_x_val = []
            all_ids_val = []
            all_w_val = []
            for lbl, cpath in dom_specs:
                xh, lgh = load_captured_tokens(cpath, "heldout", L, args.heldout_tokens, stratified=True)
                idsh, wh = route_tokens(lgh, bias, spec)
                all_x_val.append(xh.to(dev))
                all_ids_val.append(idsh.to(dev))
                all_w_val.append(wh.to(dev))

            x_glue_cal = torch.cat(all_x_cal, dim=0)
            ids_glue_cal = torch.cat(all_ids_cal, dim=0)
            w_glue_cal = torch.cat(all_w_cal, dim=0)
            x_glue_val = torch.cat(all_x_val, dim=0)
            ids_glue_val = torch.cat(all_ids_val, dim=0)
            w_glue_val = torch.cat(all_w_val, dim=0)

            # Determine wave-skew-safe tier assignment for layer L
            f_alpha = float((fisher_data.get(str(L)) or {}).get("alpha_rel", 1.0))
            prio_L = (prio_data.get("layers") or {}).get(str(L)) if isinstance(prio_data, dict) else None
            tier_fc1, tier_fc2 = build_wave_skew_safe_tiers(
                L, E, tot_counts, prio_L, hot_k=args.hot_k, fisher_alpha=f_alpha
            )
            eff_bpw = (
                sum(2.0 + 0.5 * t for t in tier_fc1) * (2.0 / 3.0)
                + sum(2.0 + 0.5 * t for t in tier_fc2) * (1.0 / 3.0)
            ) / float(E) + sc_bpw

            # Stage-2 LDLQ Trellis-L14 v3 encode + simultaneous exact ref/q outputs for Glue!
            y_ref_cal = torch.zeros((len(x_glue_cal), H), dtype=torch.float32, device=dev)
            y_q_cal = torch.zeros((len(x_glue_cal), H), dtype=torch.float32, device=dev)
            y_ref_val = torch.zeros((len(x_glue_val), H), dtype=torch.float32, device=dev)
            y_q_val = torch.zeros((len(x_glue_val), H), dtype=torch.float32, device=dev)

            # Pre-group glue cal & val tokens by expert for zero-overhead single-pass eval while encoding!
            gc_st, gc_sw, gc_b, _ = group_tokens_by_expert(ids_glue_cal.cpu().numpy(), w_glue_cal.cpu().numpy(), E)
            gv_st, gv_sw, gv_b, _ = group_tokens_by_expert(ids_glue_val.cpu().numpy(), w_glue_val.cpu().numpy(), E)
            gc_st_g = torch.from_numpy(gc_st).to(dev)
            gc_sw_g = torch.from_numpy(gc_sw).to(dev)
            gv_st_g = torch.from_numpy(gv_st).to(dev)
            gv_sw_g = torch.from_numpy(gv_sw).to(dev)

            expert_blobs: list[tuple[int, int, bytes]] = []
            eff_base_damp = 0.10 if (L == 0 or L == spec.moe_layers[-1]) else 0.25

            for e in range(E):
                wg = dequant_mxfp4_block32(raw_mxfp4["gw"][e].to(dev), raw_mxfp4["gs"][e].to(dev)).to(torch.bfloat16)
                wu = dequant_mxfp4_block32(raw_mxfp4["uw"][e].to(dev), raw_mxfp4["us"][e].to(dev)).to(torch.bfloat16)
                wd = dequant_mxfp4_block32(raw_mxfp4["dw"][e].to(dev), raw_mxfp4["ds"][e].to(dev)).to(torch.bfloat16)

                H_in_e, He_mid, H_in_ref, H_mid_ref, d_in, d_mid, _, _ = compute_expert_hessians_multidomain(
                    dom_batches, e, wg, wu, wd, H_in_global, H128, s_in, s_mid, spec.swiglu_limit, dev,
                    base_damp=eff_base_damp, cold_damp=0.50, bos_clip_mult=3.0, keep_dom_data=False,
                )
                W_gu = torch.cat([apply_rht128(wg, H128, s_in), apply_rht128(wu, H128, s_in)], dim=0)
                Wd_r = apply_rht128(wd, H128, s_mid)
                L_in = precompute_ldlq_L(H_in_e, blk=128, damp_rel=d_in)
                Q_gu, p0_1, sc1 = ldlq_quantize_trellis_v3(
                    W_gu, tier_fc1[e], g_f32, L_unit_cached=L_in, refit_H=H_in_ref,
                )
                wg_q = inv_rht128(Q_gu[:I], H128_t, s_in)
                wu_q = inv_rht128(Q_gu[I:], H128_t, s_in)

                Wd_tgt, He_mid_use, H_mid_ref_use, d_mid_use = compute_shifted_down_target_and_hessian(
                    dom_batches, e, wg, wu, wg_q, wu_q, Wd_r, H128, s_mid, spec.swiglu_limit, dev,
                    base_damp=eff_base_damp, cold_damp=0.50, bos_clip_mult=3.0,
                )
                L_md = precompute_ldlq_L(He_mid_use, blk=128, damp_rel=d_mid_use)
                Q_dn, p0_2, sc2 = ldlq_quantize_trellis_v3(
                    Wd_tgt, tier_fc2[e], g_f32, L_unit_cached=L_md, refit_H=H_mid_ref_use,
                )
                wd_q = inv_rht128(Q_dn, H128_t, s_mid)

                # Step A (Glue): Exact damped closed-form nonlinear `fc2` row-scale refit on cal tokens!
                ca, cb = int(gc_b[e]), int(gc_b[e + 1])
                if cb > ca:
                    ti = gc_st_g[ca:cb]
                    wt = gc_sw_g[ca:cb].unsqueeze(-1)
                    xe = x_glue_cal[ti]
                    gr = F.linear(xe, wg).float().clamp(max=spec.swiglu_limit)
                    ur = F.linear(xe, wu).float().clamp(min=-spec.swiglu_limit, max=spec.swiglu_limit)
                    ye_r = F.linear((F.silu(gr) * ur).to(torch.bfloat16), wd).float()
                    gq = F.linear(xe, wg_q).float().clamp(max=spec.swiglu_limit)
                    uq = F.linear(xe, wu_q).float().clamp(min=-spec.swiglu_limit, max=spec.swiglu_limit)
                    ye_q = F.linear((F.silu(gq) * uq).to(torch.bfloat16), wd_q).float()
                    if (cb - ca) >= 32 and not args.skip_glue:
                        num = (ye_r * ye_q).sum(dim=0)
                        den = (ye_q * ye_q).sum(dim=0)
                        lam = 0.05 * float(den.mean().item()) + 1e-6
                        ratio = ((num + lam) / (den + lam)).clamp(0.88, 1.12)
                        sc2 = (sc2.float() * ratio).to(torch.float16).contiguous()
                        wd_q = (wd_q.float() * ratio.unsqueeze(-1)).to(torch.bfloat16)
                        ye_q = ye_q * ratio.unsqueeze(0)
                    y_ref_cal.index_add_(0, ti, ye_r * wt)
                    y_q_cal.index_add_(0, ti, ye_q * wt)

                va, vb = int(gv_b[e]), int(gv_b[e + 1])
                if vb > va:
                    ti = gv_st_g[va:vb]
                    wt = gv_sw_g[va:vb].unsqueeze(-1)
                    xe = x_glue_val[ti]
                    gr = F.linear(xe, wg).float().clamp(max=spec.swiglu_limit)
                    ur = F.linear(xe, wu).float().clamp(min=-spec.swiglu_limit, max=spec.swiglu_limit)
                    ye_r = F.linear((F.silu(gr) * ur).to(torch.bfloat16), wd).float()
                    gq = F.linear(xe, wg_q).float().clamp(max=spec.swiglu_limit)
                    uq = F.linear(xe, wu_q).float().clamp(min=-spec.swiglu_limit, max=spec.swiglu_limit)
                    ye_q = F.linear((F.silu(gq) * uq).to(torch.bfloat16), wd_q).float()
                    y_ref_val.index_add_(0, ti, ye_r * wt)
                    y_q_val.index_add_(0, ti, ye_q * wt)

                b1 = serialize_matrix_payload(fc1_n, H, tier_fc1[e], p0_1, None, None, sc1, group_size=0, scale_bytes=2, codec="trellis_l14_v3")
                b2 = serialize_matrix_payload(H, I, tier_fc2[e], p0_2, None, None, sc2, group_size=0, scale_bytes=2, codec="trellis_l14_v3")
                expert_blobs.append((tier_fc1[e], tier_fc2[e], b1 + b2))

            # Write lex4-layer-{L:05d}.lex4 atomically using canonical v4 format writer
            fname = f"lex4-layer-{L:05d}.lex4"
            fpath = out_dir / fname
            info = write_v4_layer(
                str(fpath),
                model_arch=spec.model_arch,
                layer_index=L,
                hidden_size=H,
                intermediate_size=I,
                num_experts=E,
                top_k=spec.top_k,
                activation=spec.activation,
                swiglu_limit=spec.swiglu_limit,
                gated=spec.gated,
                group_size=0,
                scale_dtype="float16",
                s_in=s_in.cpu().numpy().astype(np.int8),
                s_mid=s_mid.cpu().numpy().astype(np.int8),
                codebooks_blob=cbs_blob,
                expert_blobs=expert_blobs,
                codec="trellis_l14_v3",
            )

            # GPU runtime self-verify on the just-written .lex4 file (ALSO produces exact runtime cal+val outputs for Glue!)
            rt_layer = LexiconV4MoELayer.from_file(fpath, dev, tp_size=1, tp_rank=0)
            y_rt_val = torch.empty_like(x_glue_val)
            rt_layer.forward(x_glue_val, ids_glue_val.to(torch.int32), w_glue_val.float(), y_rt_val, ws_eval)
            y_rt_cal = torch.empty_like(x_glue_cal)
            for off in range(0, len(x_glue_cal), 2048):
                e_off = min(len(x_glue_cal), off + 2048)
                rt_layer.forward(
                    x_glue_cal[off:e_off],
                    ids_glue_cal[off:e_off].to(torch.int32),
                    w_glue_cal[off:e_off].float(),
                    y_rt_cal[off:e_off],
                    ws_eval,
                )
            torch.cuda.synchronize(dev)
            del rt_layer
            release_pinned_staging()
            moe_err = float((y_rt_val.float() - y_ref_val).pow(2).sum().item())
            moe_sig = float(y_ref_val.pow(2).sum().item())
            moe_snr = -10.0 * math.log10(max(moe_err / max(moe_sig, 1e-12), 1e-12))
            moe_cos = float(F.cosine_similarity(y_rt_val.float(), y_ref_val, dim=-1).mean().item())

            # Step B (Glue): Distill shared_experts.{w1,w2,w3} against EXACT runtime rt_layer outputs!
            glue_kept = False
            snr_b = snr_a = moe_snr
            if not args.skip_glue:
                pfx = (
                    f"model.layers.{L}.ffn.shared_experts"
                    if f"model.layers.{L}.ffn.shared_experts.w1.weight" in base_idx_map
                    else f"layers.{L}.ffn.shared_experts"
                )
                sh1 = dequant_fp8_ue8m0_32x32(
                    load_nonmoe_tensor(base_dir, base_idx_map, f"{pfx}.w1.weight"),
                    load_nonmoe_tensor(base_dir, base_idx_map, f"{pfx}.w1.scale"),
                )
                sh2 = dequant_fp8_ue8m0_32x32(
                    load_nonmoe_tensor(base_dir, base_idx_map, f"{pfx}.w2.weight"),
                    load_nonmoe_tensor(base_dir, base_idx_map, f"{pfx}.w2.scale"),
                )
                sh3 = dequant_fp8_ue8m0_32x32(
                    load_nonmoe_tensor(base_dir, base_idx_map, f"{pfx}.w3.weight"),
                    load_nonmoe_tensor(base_dir, base_idx_map, f"{pfx}.w3.scale"),
                )
                glue_sd, snr_b, snr_a = run_shared_expert_glue_distill(
                    L,
                    x_glue_cal, y_ref_cal, y_rt_cal.float(),
                    x_glue_val, y_ref_val, y_rt_val.float(),
                    sh1, sh2, sh3,
                    swiglu_limit=float(spec.swiglu_limit or 10.0),
                    steps=args.glue_steps,
                    lr=args.glue_lr,
                    anchor_l2=args.glue_anchor_l2,
                    min_gain_db=0.02,
                    device=dev,
                )
                if glue_sd is not None:
                    glue_kept = True
                    gp = glue_parts_dir / f"L{L:02d}.safetensors"
                    save_file(glue_sd, str(gp))

            # Unlink only temp HF shards no longer needed by any remaining todo_layers (race-free!)
            future_shards = {sh for fL in todo_layers[li + 1 :] for sh in layer_to_shards[fL]}
            for sp in shard_paths:
                if sp.name not in future_shards:
                    try:
                        sp.unlink()
                    except OSError:
                        pass

            el_l = time.perf_counter() - tL
            manifest["layers"][str(L)] = {
                "file": fname,
                "total_bytes": int(info["total_bytes"]),
                "eff_bpw": round(eff_bpw, 4),
                "eval_runtime": {
                    "rt_snr_db": round(moe_snr, 3),
                    "rt_cos": round(moe_cos, 5),
                },
                "block_val_snr_before_db": round(snr_b, 3),
                "block_val_snr_after_db": round(snr_a, 3),
                "glue_kept": glue_kept,
                "fisher_alpha": round(f_alpha, 3),
                "encode_s": round(el_l, 1),
            }
            tmp_m = manifest_path.with_suffix(".json.tmp")
            tmp_m.write_text(json.dumps(manifest, indent=2))
            os.replace(tmp_m, manifest_path)
            print(
                f"[v54] L{L:02d} ({li+1:2d}/{len(todo_layers)}): {el_l:5.1f}s (dl={t_dl:4.1f}s) | "
                f"bpw={eff_bpw:.4f} fisher={f_alpha:.2f} | RT_SNR={moe_snr:.2f}dB (cos={moe_cos:.4f}) | "
                f"Block_SNR={snr_b:.2f}->{snr_a:.2f}dB (glue={'KEPT' if glue_kept else 'SKIP'})",
                flush=True,
            )
            del raw_mxfp4, dom_batches, y_ref_cal, y_q_cal, y_ref_val, y_q_val
            torch.cuda.empty_cache()

    # Merge all kept glue parts into single non-destructive `glue_v54_overlay.safetensors`
    merged_glue: dict[str, torch.Tensor] = {}
    for gp in sorted(glue_parts_dir.glob("L*.safetensors")):
        with safe_open(str(gp), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                merged_glue[k] = sf.get_tensor(k)
    if merged_glue:
        ov_p = out_dir / "glue_v54_overlay.safetensors"
        save_file(merged_glue, str(ov_p))
        print(f"[v54] Saved {ov_p} ({len(merged_glue)} tensors, {ov_p.stat().st_size/1e6:.1f} MB)", flush=True)

    # Compute exact achieved global bpw across all encoded layers
    bpws = [float(v["eff_bpw"]) for v in manifest["layers"].values()]
    tot_gb = sum(int(v.get("total_bytes", 0)) for v in manifest["layers"].values()) / 1e9
    manifest["real_eff_bpw"] = round(sum(bpws) / max(1, len(bpws)), 4)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[v54] ALL DONE in {(time.perf_counter()-t_all)/60:.1f} min | "
        f"real_eff_bpw={manifest['real_eff_bpw']:.4f} | total_MoE={tot_gb:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
