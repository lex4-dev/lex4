#!/usr/bin/env python3
"""Wave v53 (F2): 3-Layer DSpark d_max=9 Offline Self-Distillation (< 14 GB VRAM).

Trains ONLY non-expert `mtp.{0,1,2}.*` parameters against real target rollouts captured by
`LEX4_DUMP_DSPARK_TRACE_DIR` (`aux_hidden` [T,3,5120] + exact top-64 target log-probs):
  - Frozen base routed experts (`5.10 GB` `dspark-layer-{0,1,2}.lex4`, Trellis-L14 v3) with
    exact on-the-fly chunked BF16 dequant + custom straight-through backward (`dX, dW_route`)
  - Frozen `embed_tokens` & `lm_head` (aliased from target checkpoint)
  - Full-rank trainable: `wkv` (auto-duplicated to `context_wkv_proj` at load time), `ffn.gate`,
    `mHC` (`hc_{attn,ffn}_{fn,base,scale}`), all `RMSNorm` + `attn_sink`, `markov_w1/w2`,
    and `confidence_head` (`[1, 5376]`, pre-`mtp.2.norm`!)
  - Rank-64 LoRA on the 16 large FP8 projections (`main_proj`, `3x(wq_a,wq_b,wo_a,wo_b,shared_w1/2/3)`),
    merged & losslessly re-quantized back to `[32, 32]` `float8_e4m3fn + float8_e8m0fnu` on export!
  - Joint objective over `d = 9` query blocks (positions `0..8`):
      1. Position-weighted full-vocab (`129,280`-way exact logsumexp) KL to target top-64 log-probs
      2. Rao-Blackwellized rejection-survival BCE on `confidence_head` for `F1` Bellman calibration
  - Exports a single non-destructive overlay `.safetensors` loaded via `LEX4_DSPARK_OVERLAY_PATH`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


# ---------------------------------------------------------------------------
# Block-scaled [32, 32] FP8 E4M3 + UE8M0 exact dequant / requant
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Exact DeepSeek-V4.1 primitives (RoPE, inv-RoPE, RMSNorm, mHC, LoRA-FP8)
# ---------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * r).to(x.dtype) * weight


def build_rope_cos_sin(max_pos: int, rope_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / float(rope_dim)))
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_pos, half]
    return freqs.cos(), freqs.sin()


def apply_rope_interleaved(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    nope_dim: int = 448,
    inverse: bool = False,
) -> torch.Tensor:
    """GPT-J interleaved RoPE (or inverse RoPE) on trailing `rope_dim` channels."""
    x_nope = x[..., :nope_dim]
    x_rope = x[..., nope_dim:].float()
    even = x_rope[..., 0::2]
    odd = x_rope[..., 1::2]
    c = cos_cache[positions]
    s = sin_cache[positions]
    while c.ndim < even.ndim:
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    if inverse:
        re = even * c + odd * s
        ro = odd * c - even * s
    else:
        re = even * c - odd * s
        ro = odd * c + even * s
    rot = torch.stack((re, ro), dim=-1).flatten(-2).to(x.dtype)
    return torch.cat((x_nope, rot), dim=-1)


def mhc_pre_delayed(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    sinkhorn_iters: int = 20,
    pre_mix: torch.Tensor | None = None,
    x_broadcast: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hc_mult = residual.shape[1]
    xf = (residual.flatten(1) if x_broadcast is None else x_broadcast).float()
    mixes = (xf @ fn.t()) * torch.rsqrt(xf.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + hc_eps
    post = torch.sigmoid(mixes[:, hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]) * hc_post_alpha
    comb = mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult) * hc_scale[2]
    comb = comb + hc_base[2 * hc_mult :].view(1, hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    layer_in = (
        residual[:, 0]
        if pre_mix is None
        else (pre_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
    )
    return post.unsqueeze(-1), comb, layer_in, pre


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
) -> torch.Tensor:
    mixed = torch.einsum("tij,tih->tjh", comb_mix.float(), residual.float())
    post_term = post_mix.float() * x.unsqueeze(1).float()
    return (mixed + post_term).to(residual.dtype)


class LoRAFP8Linear(nn.Module):
    """Frozen FP8-dequantized base weight (stored as compact FP8+UE8M0!) + trainable BF16 LoRA (A, B)."""

    def __init__(self, w_fp8: torch.Tensor, sc_e8m0: torch.Tensor, rank: int = 64, alpha: float = 64.0) -> None:
        super().__init__()
        N, K = int(w_fp8.shape[0]), int(w_fp8.shape[1])
        self.out_features = N
        self.in_features = K
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.register_buffer("w_fp8", w_fp8.contiguous())
        self.register_buffer("sc_e8m0", sc_e8m0.contiguous())
        # Initialize A Kaiming, B zero -> exact identity at step 0!
        self.lora_a = nn.Parameter(torch.empty((rank, K), dtype=torch.float32, device=w_fp8.device))
        self.lora_b = nn.Parameter(torch.zeros((N, rank), dtype=torch.float32, device=w_fp8.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def merged_bf16(self) -> torch.Tensor:
        w = dequant_fp8_ue8m0_32x32(self.w_fp8, self.sc_e8m0)
        if self.rank > 0:
            delta = (self.lora_b.to(torch.bfloat16) @ self.lora_a.to(torch.bfloat16)) * self.scaling
            w = w + delta
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_base = dequant_fp8_ue8m0_32x32(self.w_fp8, self.sc_e8m0)
        y = F.linear(x, w_base)
        if self.rank > 0:
            la = self.lora_a.to(x.dtype)
            lb = self.lora_b.to(x.dtype)
            y = y + F.linear(F.linear(x, la), lb) * self.scaling
        return y

    @torch.no_grad()
    def export_fp8_pair(self) -> tuple[torch.Tensor, torch.Tensor]:
        return quant_fp8_ue8m0_32x32(self.merged_bf16())


class GroupedWoALoRA(nn.Module):
    """Grouped `wo_a` (`[8192, 4096]` = 8 groups of `[1024, 4096]`) with per-group rank-64 LoRA."""

    def __init__(self, w_fp8: torch.Tensor, sc_e8m0: torch.Tensor, n_groups: int = 8, rank: int = 64) -> None:
        super().__init__()
        self.n_groups = n_groups
        self.out_per_g = int(w_fp8.shape[0]) // n_groups
        self.in_per_g = int(w_fp8.shape[1])
        self.rank = rank
        self.scaling = 1.0
        self.register_buffer("w_fp8", w_fp8.contiguous())
        self.register_buffer("sc_e8m0", sc_e8m0.contiguous())
        self.lora_a = nn.Parameter(torch.empty((n_groups, rank, self.in_per_g), dtype=torch.float32, device=w_fp8.device))
        self.lora_b = nn.Parameter(torch.zeros((n_groups, self.out_per_g, rank), dtype=torch.float32, device=w_fp8.device))
        for g in range(n_groups):
            nn.init.kaiming_uniform_(self.lora_a[g], a=math.sqrt(5))

    def forward(self, o_grouped: torch.Tensor) -> torch.Tensor:
        # o_grouped: [T, n_groups, in_per_g]
        w_base = dequant_fp8_ue8m0_32x32(self.w_fp8, self.sc_e8m0).view(self.n_groups, self.out_per_g, self.in_per_g)
        # Batched matmul per group: [G, T, K] @ [G, K, O] -> [G, T, O] -> [T, G*O]
        xg = o_grouped.transpose(0, 1)  # [G, T, K]
        yg = torch.bmm(xg, w_base.transpose(1, 2))
        if self.rank > 0:
            la = self.lora_a.to(xg.dtype)  # [G, R, K]
            lb = self.lora_b.to(xg.dtype)  # [G, O, R]
            yg = yg + torch.bmm(torch.bmm(xg, la.transpose(1, 2)), lb.transpose(1, 2)) * self.scaling
        return yg.transpose(0, 1).reshape(o_grouped.shape[0], self.n_groups * self.out_per_g)

    @torch.no_grad()
    def export_fp8_pair(self) -> tuple[torch.Tensor, torch.Tensor]:
        w = dequant_fp8_ue8m0_32x32(self.w_fp8, self.sc_e8m0).view(self.n_groups, self.out_per_g, self.in_per_g)
        if self.rank > 0:
            delta = torch.bmm(self.lora_b.to(torch.bfloat16), self.lora_a.to(torch.bfloat16)) * self.scaling
            w = w + delta
        return quant_fp8_ue8m0_32x32(w.reshape(self.n_groups * self.out_per_g, self.in_per_g))


# ---------------------------------------------------------------------------
# Frozen Trellis-v3 DSpark Routed MoE (`5.10 GB` for 3x128 experts) w/ exact bwd
# ---------------------------------------------------------------------------
class FrozenTrellisLayerPack:
    def __init__(self, lex4_path: Path, device: torch.device) -> None:
        from lex4.engine.blackwell_mma import get_blackwell_mma_ext
        from lex4.engine.codebooks import build_trellis_v3_lut
        from lex4.engine.encoder import make_hadamard_128
        from lex4.engine.runtime import LexiconV4MoELayer, release_pinned_staging

        self.rt = LexiconV4MoELayer.from_file(lex4_path, device, tp_size=1, tp_rank=0, keep_fraction=1.0)
        release_pinned_staging()
        self.ext = get_blackwell_mma_ext()
        _, g_f32 = build_trellis_v3_lut(device)
        self.g_lut = g_f32.to(device)
        self.H128 = make_hadamard_128(device, torch.bfloat16)
        self.s_in = self.rt.s_in.to(device=device, dtype=torch.bfloat16).view(1, 1, self.rt.H)
        self.s_mid = self.rt.s_mid.to(device=device, dtype=torch.bfloat16).view(1, 1, self.rt.I)
        self.device = device
        self.H = int(self.rt.H)
        self.I = int(self.rt.I)
        self.E = int(self.rt.E)

    def dequant_experts(self, expert_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize a small list of expert IDs -> (w_gu [C, 2I, H], w_dn [C, H, I]) BF16."""
        rt = self.rt
        dev = self.device
        cnt = int(expert_ids.numel())
        w_gu = torch.empty((cnt, 2 * self.I, self.H), dtype=torch.bfloat16, device=dev)
        w_dn = torch.empty((cnt, self.H, self.I), dtype=torch.bfloat16, device=dev)
        tiers_1 = rt.e_to_tier_fc1[expert_ids]
        locs_1 = rt.e_to_loc_fc1[expert_ids]
        tiers_2 = rt.e_to_tier_fc2[expert_ids]
        locs_2 = rt.e_to_loc_fc2[expert_ids]

        for t_id in range(7):
            m1 = (tiers_1 == t_id).nonzero(as_tuple=False).view(-1)
            if m1.numel() > 0:
                p0_t = rt.fc1_p0[t_id][locs_1[m1]].contiguous()
                sc_t = rt.fc1_sc[t_id][locs_1[m1]].contiguous()
                wr = torch.empty((int(m1.numel()), 2 * self.I, self.H), dtype=torch.bfloat16, device=dev)
                self.ext.v46_trellis_v3_dequant_bf16(p0_t, sc_t, self.g_lut, wr, t_id, 2 * self.I, self.H)
                wo = torch.matmul(wr.view(-1, 128), self.H128).view(int(m1.numel()), 2 * self.I, self.H) * self.s_in
                w_gu[m1] = wo
            m2 = (tiers_2 == t_id).nonzero(as_tuple=False).view(-1)
            if m2.numel() > 0:
                p0_t = rt.fc2_p0[t_id][locs_2[m2]].contiguous()
                sc_t = rt.fc2_sc[t_id][locs_2[m2]].contiguous()
                wr = torch.empty((int(m2.numel()), self.H, self.I), dtype=torch.bfloat16, device=dev)
                self.ext.v46_trellis_v3_dequant_bf16(p0_t, sc_t, self.g_lut, wr, t_id, self.H, self.I)
                wo = torch.matmul(wr.view(-1, 128), self.H128).view(int(m2.numel()), self.H, self.I) * self.s_mid
                w_dn[m2] = wo
        return w_gu, w_dn


class _FrozenTrellisMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        pack: FrozenTrellisLayerPack,
        swiglu_limit: float,
    ) -> torch.Tensor:
        # x: [T, H] bf16, topk_ids: [T, K] int64, topk_weights: [T, K] float32
        T, H = x.shape
        I = pack.I
        K = topk_ids.shape[1]
        flat_e = topk_ids.reshape(-1)
        flat_tok = torch.arange(T, device=x.device, dtype=torch.int64).unsqueeze(1).expand(T, K).reshape(-1)
        flat_w = topk_weights.reshape(-1)
        order = torch.argsort(flat_e)
        s_e = flat_e[order]
        s_tok = flat_tok[order]
        s_w = flat_w[order]
        uniq_e, counts = torch.unique_consecutive(s_e, return_counts=True)
        offsets = torch.zeros(uniq_e.numel() + 1, dtype=torch.int64, device=x.device)
        offsets[1:] = torch.cumsum(counts, dim=0)

        out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
        chunk = 16
        n_u = int(uniq_e.numel())
        off_cpu = offsets.cpu().tolist()
        for c0 in range(0, n_u, chunk):
            c1 = min(n_u, c0 + chunk)
            w_gu, w_dn = pack.dequant_experts(uniq_e[c0:c1])
            for j in range(c1 - c0):
                a, b = off_cpu[c0 + j], off_cpu[c0 + j + 1]
                t_idx = s_tok[a:b]
                xe = x[t_idx]
                gu = F.linear(xe, w_gu[j]).float()
                g = gu[:, :I].clamp(max=swiglu_limit)
                u = gu[:, I:].clamp(min=-swiglu_limit, max=swiglu_limit)
                mid = (F.silu(g) * u).to(torch.bfloat16)
                ye = F.linear(mid, w_dn[j]).float() * s_w[a:b].unsqueeze(-1)
                out.index_add_(0, t_idx, ye)

        ctx.pack = pack
        ctx.swiglu_limit = swiglu_limit
        ctx.save_for_backward(x, uniq_e, offsets, s_tok, s_w, order)
        ctx.topk_shape = topk_weights.shape
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, uniq_e, offsets, s_tok, s_w, order = ctx.saved_tensors
        pack: FrozenTrellisLayerPack = ctx.pack
        lim = float(ctx.swiglu_limit)
        T, H = x.shape
        I = pack.I
        dx = torch.zeros((T, H), dtype=torch.float32, device=x.device)
        ds_w = torch.zeros_like(s_w)

        chunk = 16
        n_u = int(uniq_e.numel())
        off_cpu = offsets.cpu().tolist()
        for c0 in range(0, n_u, chunk):
            c1 = min(n_u, c0 + chunk)
            w_gu, w_dn = pack.dequant_experts(uniq_e[c0:c1])
            for j in range(c1 - c0):
                a, b = off_cpu[c0 + j], off_cpu[c0 + j + 1]
                t_idx = s_tok[a:b]
                xe = x[t_idx]
                we = s_w[a:b]
                go = grad_out[t_idx].float()
                gu = F.linear(xe, w_gu[j]).float()
                g_raw = gu[:, :I]
                u_raw = gu[:, I:]
                g = g_raw.clamp(max=lim)
                u = u_raw.clamp(min=-lim, max=lim)
                sig_g = torch.sigmoid(g)
                silu_g = g * sig_g
                mid = (silu_g * u).to(torch.bfloat16)
                ye_unw = F.linear(mid, w_dn[j]).float()
                # dL/d(weight)
                ds_w[a:b] = (go * ye_unw).sum(dim=-1)
                # dL/d(mid)
                d_ye = (go * we.unsqueeze(-1)).to(torch.bfloat16)
                d_mid = F.linear(d_ye, w_dn[j].t()).float()
                # d(silu(g)*u)/dg and /du with clamp masks
                dsilu = sig_g * (1.0 + g * (1.0 - sig_g))
                d_g = (d_mid * u * dsilu) * (g_raw <= lim).float()
                d_u = (d_mid * silu_g) * ((u_raw >= -lim) & (u_raw <= lim)).float()
                d_gu = torch.cat((d_g, d_u), dim=-1).to(torch.bfloat16)
                d_xe = F.linear(d_gu, w_gu[j].t()).float()
                dx.index_add_(0, t_idx, d_xe)

        d_flat_w = torch.empty_like(ds_w)
        d_flat_w[order] = ds_w
        return dx.to(x.dtype), None, d_flat_w.view(ctx.topk_shape), None, None


# ---------------------------------------------------------------------------
# Exact 3-Layer DSpark Draft Model (`mtp.{0,1,2}.*`)
# ---------------------------------------------------------------------------
class DSparkLayerTrain(nn.Module):
    def __init__(self, idx: int, loader, pack: FrozenTrellisLayerPack, lora_rank: int = 64) -> None:
        super().__init__()
        p = f"mtp.{idx}"
        self.idx = idx
        self.pack = pack
        self.n_heads = 64
        self.head_dim = 512
        self.nope_dim = 448
        self.o_groups = 8
        self.heads_per_g = 8
        self.scale = self.head_dim ** -0.5
        self.swiglu_limit = 10.0

        # Norms + sinks + mHC (full trainable FP32/BF16)
        self.attn_norm = nn.Parameter(loader(f"{p}.attn_norm.weight").float())
        self.ffn_norm = nn.Parameter(loader(f"{p}.ffn_norm.weight").float())
        self.q_norm = nn.Parameter(loader(f"{p}.attn.q_norm.weight").float())
        self.kv_norm = nn.Parameter(loader(f"{p}.attn.kv_norm.weight").float())
        self.attn_sink = nn.Parameter(loader(f"{p}.attn.attn_sink").float())

        self.hc_attn_fn = nn.Parameter(loader(f"{p}.hc_attn_fn").float())
        self.hc_attn_base = nn.Parameter(loader(f"{p}.hc_attn_base").float())
        self.hc_attn_scale = nn.Parameter(loader(f"{p}.hc_attn_scale").float())
        self.hc_ffn_fn = nn.Parameter(loader(f"{p}.hc_ffn_fn").float())
        self.hc_ffn_base = nn.Parameter(loader(f"{p}.hc_ffn_base").float())
        self.hc_ffn_scale = nn.Parameter(loader(f"{p}.hc_ffn_scale").float())

        # Full-rank trainable wkv (only 2.62M params -> auto-updates BOTH context_wkv & self_wkv!)
        wkv_bf16 = dequant_fp8_ue8m0_32x32(loader(f"{p}.attn.wkv.weight"), loader(f"{p}.attn.wkv.scale"))
        self.wkv = nn.Parameter(wkv_bf16.float())

        # LoRA-FP8 large projections
        self.wq_a = LoRAFP8Linear(loader(f"{p}.attn.wq_a.weight"), loader(f"{p}.attn.wq_a.scale"), rank=lora_rank)
        self.wq_b = LoRAFP8Linear(loader(f"{p}.attn.wq_b.weight"), loader(f"{p}.attn.wq_b.scale"), rank=lora_rank)
        self.wo_a = GroupedWoALoRA(loader(f"{p}.attn.wo_a.weight"), loader(f"{p}.attn.wo_a.scale"), n_groups=8, rank=lora_rank)
        self.wo_b = LoRAFP8Linear(loader(f"{p}.attn.wo_b.weight"), loader(f"{p}.attn.wo_b.scale"), rank=lora_rank)

        # Shared experts (LoRA-FP8)
        self.sh_w1 = LoRAFP8Linear(loader(f"{p}.ffn.shared_experts.w1.weight"), loader(f"{p}.ffn.shared_experts.w1.scale"), rank=lora_rank)
        self.sh_w2 = LoRAFP8Linear(loader(f"{p}.ffn.shared_experts.w2.weight"), loader(f"{p}.ffn.shared_experts.w2.scale"), rank=lora_rank)
        self.sh_w3 = LoRAFP8Linear(loader(f"{p}.ffn.shared_experts.w3.weight"), loader(f"{p}.ffn.shared_experts.w3.scale"), rank=lora_rank)

        # Router gate (full trainable)
        self.gate_w = nn.Parameter(loader(f"{p}.ffn.gate.weight").float())
        self.gate_bias = nn.Parameter(loader(f"{p}.ffn.gate.bias").float())

    def project_context_kv(
        self,
        main_x: torch.Tensor,
        ctx_pos: torch.Tensor,
        cos_c: torch.Tensor,
        sin_c: torch.Tensor,
    ) -> torch.Tensor:
        # main_x: [B, W, 5120] -> kv_ctx: [B, W, 512]
        kv = F.linear(main_x, self.wkv.to(main_x.dtype))
        kv = rms_norm(kv, self.kv_norm.to(main_x.dtype))
        return apply_rope_interleaved(kv, ctx_pos, cos_c, sin_c, nope_dim=self.nope_dim, inverse=False)

    def forward_block(
        self,
        x_in: torch.Tensor,
        residual: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        pre_mix: torch.Tensor | None,
        ctx_kv: torch.Tensor,
        ctx_pos: torch.Tensor,
        ctx_mask: torch.Tensor,
        q_pos: torch.Tensor,
        cos_c: torch.Tensor,
        sin_c: torch.Tensor,
    ):
        # x_in: [B*d, 4, H] (for layer 0) or [B*d, H] (for layers 1,2)
        B, d = q_pos.shape
        T = B * d
        if residual is None:
            residual = x_in
            post_mix, res_mix, x, attn_pre = mhc_pre_delayed(
                residual, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, pre_mix=pre_mix
            )
        else:
            residual = mhc_post(x_in, residual, post_mix, res_mix)
            post_mix, res_mix, x, attn_pre = mhc_pre_delayed(
                residual, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, pre_mix=pre_mix
            )

        # --- Attention (64-head MQA over [ctx_kv (W), q_kv (d)] non-causal + attn_sink) ---
        x_a = rms_norm(x, self.attn_norm.to(x.dtype))
        qr = rms_norm(self.wq_a(x_a), self.q_norm.to(x.dtype))
        q = self.wq_b(qr).view(B, d, self.n_heads, self.head_dim)
        q_pos_flat = q_pos.reshape(T)
        q = apply_rope_interleaved(q, q_pos, cos_c, sin_c, nope_dim=self.nope_dim, inverse=False)  # [B, d, 64, 512]

        q_kv = rms_norm(F.linear(x_a, self.wkv.to(x.dtype)), self.kv_norm.to(x.dtype)).view(B, d, self.head_dim)
        q_kv = apply_rope_interleaved(q_kv, q_pos, cos_c, sin_c, nope_dim=self.nope_dim, inverse=False)

        kv_all = torch.cat((ctx_kv, q_kv), dim=1)  # [B, W + d, 512]
        # Scores: [B, 64, d, W + d]
        q_bh = q.transpose(1, 2)  # [B, 64, d, 512]
        scores = torch.matmul(q_bh.float(), kv_all.float().unsqueeze(1).transpose(-1, -2)) * self.scale
        # Mask invalid context slots + exact per-query-slot sliding_window=128 (matches DEEPSEEK_SPARSE_SWA!)
        kv_pos = torch.cat((ctx_pos, q_pos), dim=1)  # [B, W + d]
        valid_kv = torch.cat((ctx_mask, torch.ones((B, d), dtype=torch.bool, device=x.device)), dim=1)  # [B, W+d]
        swa_ok = (q_pos[:, :, None] - kv_pos[:, None, :]) < 128  # [B, d, W+d]
        full_mask = valid_kv[:, None, :] & swa_ok  # [B, d, W+d]
        scores = scores.masked_fill(~full_mask[:, None, :, :], float("-inf"))
        # Append per-head learnable attention sink (value = 0)
        sink = self.attn_sink.view(1, self.n_heads, 1, 1).expand(B, self.n_heads, d, 1)
        scores_s = torch.cat((scores, sink), dim=-1)
        probs = torch.softmax(scores_s, dim=-1)[..., :-1].to(x.dtype)  # drop sink mass
        o = torch.matmul(probs, kv_all.unsqueeze(1))  # [B, 64, d, 512]
        o = o.transpose(1, 2).reshape(T, self.n_heads, self.head_dim)
        # Inverse RoPE on attention output before grouped wo_a -> wo_b!
        o_inv = apply_rope_interleaved(o, q_pos_flat, cos_c, sin_c, nope_dim=self.nope_dim, inverse=True)
        o_grp = o_inv.view(T, self.o_groups, self.heads_per_g * self.head_dim)
        attn_out = self.wo_b(self.wo_a(o_grp))

        # --- FFN mHC + Shared Experts + Frozen Trellis Routed MoE ---
        residual = mhc_post(attn_out, residual, post_mix, res_mix)
        post_mix, res_mix, x_f, ffn_pre = mhc_pre_delayed(
            residual, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, pre_mix=attn_pre
        )
        x_fn = rms_norm(x_f, self.ffn_norm.to(x_f.dtype))

        # Shared expert (SwiGLU w/ limit 10.0)
        sg = self.sh_w1(x_fn).float().clamp(max=self.swiglu_limit)
        su = self.sh_w3(x_fn).float().clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        sh_out = self.sh_w2((F.silu(sg) * su).to(x_fn.dtype))

        # Routed MoE (`sqrtsoftplus`, top_k=3, scale=1.5)
        r_logits = F.linear(x_fn.float(), self.gate_w)
        r_scores = F.softplus(r_logits).sqrt()
        _, topk_ids = torch.topk(r_scores + self.gate_bias.unsqueeze(0), k=3, dim=-1)
        topk_w = r_scores.gather(1, topk_ids)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * 1.5
        routed_out = _FrozenTrellisMoEFn.apply(x_fn, topk_ids, topk_w, self.pack, self.swiglu_limit)

        ffn_out = sh_out + routed_out
        return ffn_out, residual, post_mix, res_mix, ffn_pre


class DSparkV53TrainModel(nn.Module):
    def __init__(self, model_dir: Path, device: torch.device, lora_rank: int = 64) -> None:
        super().__init__()
        idx_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        handles: dict[str, Any] = {}

        def _load(k: str) -> torch.Tensor:
            sh = idx_map[k]
            if sh not in handles:
                handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")
            return handles[sh].get_tensor(k).to(device)

        # Frozen target embed_tokens & lm_head (2.65 GB BF16)
        emb_key = next(k for k in ("embed.weight", "embed_tokens.weight", "model.embed_tokens.weight") if k in idx_map)
        lm_key = next(k for k in ("head.weight", "lm_head.weight") if k in idx_map)
        self.register_buffer("embed_w", _load(emb_key).to(torch.bfloat16))
        self.register_buffer("lm_head_w", _load(lm_key).to(torch.bfloat16))

        # Context combiner (`mtp.0.main_proj`, `mtp.0.main_norm`)
        self.main_proj = LoRAFP8Linear(_load("mtp.0.main_proj.weight"), _load("mtp.0.main_proj.scale"), rank=lora_rank)
        self.main_norm = nn.Parameter(_load("mtp.0.main_norm.weight").float())

        # 3 Draft Layers with frozen Trellis-v3 routed experts (`5.10 GB` total)
        self.layers = nn.ModuleList()
        for l_idx in range(3):
            pack = FrozenTrellisLayerPack(model_dir / f"dspark-layer-{l_idx}.lex4", device)
            self.layers.append(DSparkLayerTrain(l_idx, _load, pack, lora_rank=lora_rank))

        # Output head stack (`mtp.2.norm`, `markov_w1/w2`, `confidence_head`)
        self.out_norm = nn.Parameter(_load("mtp.2.norm.weight").float())
        self.markov_w1 = nn.Parameter(_load("mtp.2.markov_head.embed.weight").float())
        self.markov_w2 = nn.Parameter(_load("mtp.2.markov_head.head.weight").float())
        self.conf_proj = nn.Parameter(_load("mtp.2.confidence_head.proj.weight").float())  # [1, 5376]

        # Plain RoPE cache (shift-invariant! Per-row positions shifted to [0..W+d] work up to 1M+ ctx in <0.1 MB!)
        cos_c, sin_c = build_rope_cos_sin(512, 64, 10000.0, device)
        self.register_buffer("cos_c", cos_c)
        self.register_buffer("sin_c", sin_c)
        handles.clear()

    def forward_blocks(
        self,
        ctx_aux: torch.Tensor,      # [B, W, 15360] bf16
        ctx_pos: torch.Tensor,      # [B, W] int64
        ctx_mask: torch.Tensor,     # [B, W] bool
        q_ids: torch.Tensor,        # [B, d] int64 ([anchor, 128799, ..., 128799])
        q_pos: torch.Tensor,        # [B, d] int64 ([p, p+1, ..., p+d-1])
    ) -> torch.Tensor:
        """Return pre-norm collapsed head hidden `[B, d, 5120]` BF16."""
        B, d = q_ids.shape
        main_x = rms_norm(self.main_proj(ctx_aux), self.main_norm.to(ctx_aux.dtype))
        q_emb = F.embedding(q_ids.reshape(-1), self.embed_w)  # [B*d, 5120]
        h = q_emb.unsqueeze(1).repeat(1, 4, 1)  # [B*d, 4, 5120]
        residual = post_mix = res_mix = pre_mix = None
        for layer in self.layers:
            ctx_kv = layer.project_context_kv(main_x, ctx_pos, self.cos_c, self.sin_c)
            h, residual, post_mix, res_mix, pre_mix = layer.forward_block(
                h, residual, post_mix, res_mix, pre_mix,
                ctx_kv, ctx_pos, ctx_mask, q_pos, self.cos_c, self.sin_c,
            )
        h_post = mhc_post(h, residual, post_mix, res_mix)
        h_pre_norm = (pre_mix.unsqueeze(-1) * h_post.float()).sum(dim=1).to(torch.bfloat16)
        return h_pre_norm.view(B, d, 5120)

    @torch.no_grad()
    def export_overlay_state(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        w, sc = self.main_proj.export_fp8_pair()
        out["mtp.0.main_proj.weight"] = w.cpu()
        out["mtp.0.main_proj.scale"] = sc.cpu()
        out["mtp.0.main_norm.weight"] = self.main_norm.to(torch.bfloat16).cpu()

        for l_idx, ly in enumerate(self.layers):
            p = f"mtp.{l_idx}"
            out[f"{p}.attn_norm.weight"] = ly.attn_norm.to(torch.bfloat16).cpu()
            out[f"{p}.ffn_norm.weight"] = ly.ffn_norm.to(torch.bfloat16).cpu()
            out[f"{p}.attn.q_norm.weight"] = ly.q_norm.to(torch.bfloat16).cpu()
            out[f"{p}.attn.kv_norm.weight"] = ly.kv_norm.to(torch.bfloat16).cpu()
            out[f"{p}.attn.attn_sink"] = ly.attn_sink.to(torch.float32).cpu()
            out[f"{p}.hc_attn_fn"] = ly.hc_attn_fn.to(torch.float32).cpu()
            out[f"{p}.hc_attn_base"] = ly.hc_attn_base.to(torch.float32).cpu()
            out[f"{p}.hc_attn_scale"] = ly.hc_attn_scale.to(torch.float32).cpu()
            out[f"{p}.hc_ffn_fn"] = ly.hc_ffn_fn.to(torch.float32).cpu()
            out[f"{p}.hc_ffn_base"] = ly.hc_ffn_base.to(torch.float32).cpu()
            out[f"{p}.hc_ffn_scale"] = ly.hc_ffn_scale.to(torch.float32).cpu()

            wkv_q, wkv_s = quant_fp8_ue8m0_32x32(ly.wkv.to(torch.bfloat16))
            out[f"{p}.attn.wkv.weight"] = wkv_q.cpu()
            out[f"{p}.attn.wkv.scale"] = wkv_s.cpu()

            for name, mod in [
                ("attn.wq_a", ly.wq_a),
                ("attn.wq_b", ly.wq_b),
                ("attn.wo_a", ly.wo_a),
                ("attn.wo_b", ly.wo_b),
                ("ffn.shared_experts.w1", ly.sh_w1),
                ("ffn.shared_experts.w2", ly.sh_w2),
                ("ffn.shared_experts.w3", ly.sh_w3),
            ]:
                wq, ws = mod.export_fp8_pair()
                out[f"{p}.{name}.weight"] = wq.cpu()
                out[f"{p}.{name}.scale"] = ws.cpu()

            out[f"{p}.ffn.gate.weight"] = ly.gate_w.to(torch.bfloat16).cpu()
            out[f"{p}.ffn.gate.bias"] = ly.gate_bias.to(torch.float32).cpu()

        out["mtp.2.norm.weight"] = self.out_norm.to(torch.bfloat16).cpu()
        out["mtp.2.markov_head.embed.weight"] = self.markov_w1.to(torch.bfloat16).cpu()
        out["mtp.2.markov_head.head.weight"] = self.markov_w2.to(torch.bfloat16).cpu()
        out["mtp.2.confidence_head.proj.weight"] = self.conf_proj.to(torch.bfloat16).cpu()
        return out


# ---------------------------------------------------------------------------
# Trace Dataset & Block Sampler
# ---------------------------------------------------------------------------
class DSparkTraceCorpus:
    def __init__(self, trace_dir: Path, d_max: int = 9, ctx_win: int = 128) -> None:
        self.d_max = d_max
        self.ctx_win = ctx_win
        self.chunks: list[dict[str, torch.Tensor]] = []
        self.anchors: list[tuple[int, int]] = []  # (chunk_idx, anchor_local_idx)
        files = sorted(trace_dir.glob("trace_*.pt"))
        assert files, f"No trace_*.pt files in {trace_dir}"
        for ci, fp in enumerate(files):
            rec = torch.load(fp, map_location="cpu", weights_only=False)
            T = int(rec["input_ids"].shape[0])
            pos = rec["positions"]
            if T < d_max + 16:
                continue
            self.chunks.append(rec)
            # Valid anchors: contiguous [a..a+d_max], >=8 prior ctx tokens, and non-zero target logp/aux!
            p_np = pos.numpy()
            lp0 = rec["top_logp"][:, 0].numpy()
            aux_ok = (rec["aux_hidden"][:, 0, :8].abs().sum(dim=-1) > 0).numpy()
            for a in range(8, T - d_max - 1):
                if (
                    int(p_np[a + d_max] - p_np[a]) == d_max
                    and int(p_np[a] - p_np[a - 1]) == 1
                    and lp0[a] > -11.0
                    and bool(aux_ok[a - 1])
                ):
                    self.anchors.append((len(self.chunks) - 1, a))
        print(
            f"[trace] Loaded {len(self.chunks)} chunks, {len(self.anchors):,} valid d={d_max} anchor blocks",
            flush=True,
        )

    def sample_batch(self, anchor_indices: list[int], device: torch.device, noise_id: int = 128799):
        B = len(anchor_indices)
        W = self.ctx_win
        d = self.d_max
        ctx_aux = torch.zeros((B, W, 15360), dtype=torch.bfloat16)
        ctx_pos = torch.zeros((B, W), dtype=torch.int64)
        ctx_mask = torch.zeros((B, W), dtype=torch.bool)
        q_ids = torch.full((B, d), noise_id, dtype=torch.int64)
        q_pos = torch.zeros((B, d), dtype=torch.int64)
        prev_ids = torch.zeros((B, d), dtype=torch.int64)
        tgt_idx = torch.zeros((B, d, 64), dtype=torch.int64)
        tgt_lp = torch.zeros((B, d, 64), dtype=torch.float32)

        for bi, ai in enumerate(anchor_indices):
            ci, a = self.anchors[ai]
            rec = self.chunks[ci]
            ids = rec["input_ids"]
            pos = rec["positions"]
            aux = rec["aux_hidden"]  # [T, 3, 5120]
            # Context tokens strictly before anchor `a` belonging to same sequence (contiguous pos)
            a_pos = int(pos[a].item())
            lo = max(0, a - W)
            # Clip lo so all context tokens have pos[k] == a_pos - (a - k)
            while lo < a and int(pos[lo].item()) != (a_pos - (a - lo)):
                lo += 1
            c_len = a - lo
            # Plain RoPE is strictly shift-invariant: shift each block by -base_pos -> [0 .. c_len + d - 1]
            # (zero clamping collapse even on >16K..1M context traces!)
            base_pos = int(pos[lo].item()) if c_len > 0 else a_pos
            if c_len > 0:
                ctx_aux[bi, W - c_len :] = aux[lo:a].reshape(c_len, 15360)
                ctx_pos[bi, W - c_len :] = (pos[lo:a].to(torch.int64) - base_pos).clamp(0, 511)
                ctx_mask[bi, W - c_len :] = True
            q_ids[bi, 0] = int(ids[a].item())
            q_pos[bi] = (torch.arange(d, dtype=torch.int64) + (a_pos - base_pos)).clamp(0, 511)
            # Markov prev token at slot j predicts token at a + j + 1 using prev = ids[a + j]
            prev_ids[bi] = ids[a : a + d].to(torch.int64)
            # Target distribution predicting token at a + j + 1 is logits at position a + j!
            tgt_idx[bi] = rec["top_idx"][a : a + d].to(torch.int64)
            tgt_lp[bi] = rec["top_logp"][a : a + d].float()

        return (
            ctx_aux.to(device, non_blocking=True),
            ctx_pos.to(device, non_blocking=True),
            ctx_mask.to(device, non_blocking=True),
            q_ids.to(device, non_blocking=True),
            q_pos.to(device, non_blocking=True),
            prev_ids.to(device, non_blocking=True),
            tgt_idx.to(device, non_blocking=True),
            tgt_lp.to(device, non_blocking=True),
        )


def eval_batch_metrics(
    model: DSparkV53TrainModel,
    corpus: DSparkTraceCorpus,
    val_indices: list[int],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    model.eval()
    d = corpus.d_max
    ce_sum = torch.zeros(d, device=device)
    top1_sum = torch.zeros(d, device=device)
    acc_sum = torch.zeros(d, device=device)
    conf_sum = torch.zeros(d, device=device)
    bce_sum = 0.0
    n_tot = 0
    with torch.no_grad():
        for off in range(0, len(val_indices), batch_size):
            sub = val_indices[off : off + batch_size]
            ctx_aux, ctx_pos, ctx_mask, q_ids, q_pos, prev_ids, tgt_idx, tgt_lp = corpus.sample_batch(sub, device)
            B = len(sub)
            h_pre = model.forward_blocks(ctx_aux, ctx_pos, ctx_mask, q_ids, q_pos)  # [B, d, 5120]
            h_norm = rms_norm(h_pre, model.out_norm.to(h_pre.dtype))
            m_emb = F.embedding(prev_ids, model.markov_w1.to(h_pre.dtype))  # [B, d, 256]
            logits = (F.linear(h_norm, model.lm_head_w) + F.linear(m_emb, model.markov_w2.to(h_pre.dtype))).float()
            lse = torch.logsumexp(logits, dim=-1)  # [B, d]
            z_tgt = logits.gather(-1, tgt_idx)  # [B, d, 64]
            p_tgt = torch.softmax(tgt_lp, dim=-1)
            ce = lse - (p_tgt * z_tgt).sum(dim=-1)  # [B, d]
            # Greedy top1 match vs target argmax
            pred_top1 = logits.argmax(dim=-1)
            top1_ok = (pred_top1 == tgt_idx[:, :, 0]).float()
            # Expected T=1.0 single-token acceptance rate using UNRENORMALIZED full-vocab target probs exp(tgt_lp)!
            q_top64 = torch.exp((z_tgt - lse.unsqueeze(-1)).clamp(min=-30.0, max=0.0))
            p_tgt_true = torch.exp(tgt_lp.clamp(min=-30.0, max=0.0))
            exp_acc = torch.minimum(p_tgt_true, q_top64).sum(dim=-1).clamp(0.0, 1.0)
            # Confidence head prediction
            conf_in = torch.cat((h_pre.float(), m_emb.float()), dim=-1)
            conf_logits = F.linear(conf_in, model.conf_proj).squeeze(-1)
            conf_p = torch.sigmoid(conf_logits)
            bce = F.binary_cross_entropy_with_logits(conf_logits, exp_acc, reduction="sum")

            ce_sum += ce.sum(dim=0)
            top1_sum += top1_ok.sum(dim=0)
            acc_sum += exp_acc.sum(dim=0)
            conf_sum += conf_p.sum(dim=0)
            bce_sum += float(bce.item())
            n_tot += B
    model.train()
    acc_pos = (acc_sum / max(1, n_tot)).cpu().tolist()
    cum_acc = []
    prod = 1.0
    for a in acc_pos:
        prod *= a
        cum_acc.append(prod)
    return {
        "ce_pos": [round(x, 4) for x in (ce_sum / max(1, n_tot)).cpu().tolist()],
        "top1_pos": [round(x, 3) for x in (top1_sum / max(1, n_tot)).cpu().tolist()],
        "acc_pos": [round(x, 3) for x in acc_pos],
        "cum_acc": [round(x, 3) for x in cum_acc],
        "exp_len": round(1.0 + sum(cum_acc), 3),
        "conf_pos": [round(x, 3) for x in (conf_sum / max(1, n_tot)).cpu().tolist()],
        "conf_bce": round(bce_sum / max(1, n_tot * d), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out-overlay", required=True)
    ap.add_argument("--d-max", type=int, default=9)
    ap.add_argument("--ctx-win", type=int, default=128)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--conf-weight", type=float, default=0.5)
    ap.add_argument("--pos-decay", type=float, default=0.92)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    t0 = time.perf_counter()

    corpus = DSparkTraceCorpus(Path(args.trace_dir), d_max=args.d_max, ctx_win=args.ctx_win)
    all_idx = list(range(len(corpus.anchors)))
    # Hold out last 5% of chunks/anchors cleanly (no overlap!)
    n_val = min(512, max(64, len(all_idx) // 20))
    val_idx = all_idx[-n_val:]
    train_idx = all_idx[:-n_val]
    # Subsample stride-4 if huge so epoch diversity is maximal
    if len(train_idx) > 40000:
        train_idx = train_idx[::2]
    print(f"[train] train_anchors={len(train_idx):,}  val_anchors={len(val_idx):,}", flush=True)

    model = DSparkV53TrainModel(Path(args.model_dir), device=device, lora_rank=args.lora_rank)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[train] DSparkV53TrainModel ready in {time.perf_counter()-t0:.1f}s | "
        f"trainable={n_params/1e6:.2f}M | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    m0 = eval_batch_metrics(model, corpus, val_idx[:256], device, batch_size=args.batch_size)
    print(f"[eval step=0000] exp_len={m0['exp_len']} conf_bce={m0['conf_bce']}", flush=True)
    print(f"  acc_pos ={m0['acc_pos']}", flush=True)
    print(f"  conf_pos={m0['conf_pos']}", flush=True)
    print(f"  top1_pos={m0['top1_pos']}", flush=True)
    print(f"  ce_pos  ={m0['ce_pos']}", flush=True)
    if args.self_test_only:
        return

    # Position weights: emphasize extended slots 4..8 slightly while preserving 0..4!
    pos_w = torch.tensor([args.pos_decay ** j for j in range(args.d_max)], device=device, dtype=torch.float32)
    pos_w = pos_w / pos_w.mean()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    best_exp_len = m0["exp_len"]
    best_state: dict[str, torch.Tensor] | None = None

    t_tr = time.perf_counter()
    for step in range(1, args.steps + 1):
        # Warmup + cosine LR schedule
        if step <= 40:
            lr_now = args.lr * (step / 40.0)
        else:
            prog = (step - 40) / max(1, args.steps - 40)
            lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        loss_kl_acc = 0.0
        loss_conf_acc = 0.0
        for _ in range(args.grad_accum):
            sub = random.sample(train_idx, min(args.batch_size, len(train_idx)))
            ctx_aux, ctx_pos, ctx_mask, q_ids, q_pos, prev_ids, tgt_idx, tgt_lp = corpus.sample_batch(sub, device)
            h_pre = model.forward_blocks(ctx_aux, ctx_pos, ctx_mask, q_ids, q_pos)
            h_norm = rms_norm(h_pre, model.out_norm.to(h_pre.dtype))
            m_emb = F.embedding(prev_ids, model.markov_w1.to(h_pre.dtype))
            logits = (F.linear(h_norm, model.lm_head_w) + F.linear(m_emb, model.markov_w2.to(h_pre.dtype))).float()
            lse = torch.logsumexp(logits, dim=-1)
            z_tgt = logits.gather(-1, tgt_idx)
            p_tgt = torch.softmax(tgt_lp, dim=-1)
            ce = lse - (p_tgt * z_tgt).sum(dim=-1)  # [B, d]
            loss_kl = (ce * pos_w.unsqueeze(0)).mean()

            # Rao-Blackwellized exact acceptance target using unrenormalized full-vocab target probs exp(tgt_lp)!
            with torch.no_grad():
                q_top64 = torch.exp((z_tgt - lse.unsqueeze(-1)).clamp(min=-30.0, max=0.0))
                p_tgt_true = torch.exp(tgt_lp.clamp(min=-30.0, max=0.0))
                exp_acc = torch.minimum(p_tgt_true, q_top64).sum(dim=-1).clamp(0.0, 1.0)
            conf_in = torch.cat((h_pre.detach().float(), m_emb.detach().float()), dim=-1)
            conf_logits = F.linear(conf_in, model.conf_proj).squeeze(-1)
            loss_conf = F.binary_cross_entropy_with_logits(conf_logits, exp_acc)

            loss = (loss_kl + args.conf_weight * loss_conf) / float(args.grad_accum)
            loss.backward()
            loss_kl_acc += float(loss_kl.item()) / float(args.grad_accum)
            loss_conf_acc += float(loss_conf.item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 30 == 0 or step == 1:
            el = time.perf_counter() - t_tr
            print(
                f"[step {step:4d}/{args.steps}] lr={lr_now:.2e} kl_ce={loss_kl_acc:.4f} "
                f"conf_bce={loss_conf_acc:.4f} peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB ({el/60:.1f}m)",
                flush=True,
            )
        if step % args.eval_every == 0 or step == args.steps:
            mv = eval_batch_metrics(model, corpus, val_idx[:256], device, batch_size=args.batch_size)
            print(f"[eval step={step:04d}] exp_len={mv['exp_len']} (base={m0['exp_len']}) conf_bce={mv['conf_bce']}", flush=True)
            print(f"  acc_pos ={mv['acc_pos']}", flush=True)
            print(f"  conf_pos={mv['conf_pos']}", flush=True)
            print(f"  top1_pos={mv['top1_pos']}", flush=True)
            if mv["exp_len"] >= best_exp_len:
                best_exp_len = mv["exp_len"]
                best_state = model.export_overlay_state()

    out_p = Path(args.out_overlay)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    final_state = best_state if best_state is not None else model.export_overlay_state()
    tmp_p = out_p.with_suffix(".safetensors.tmp")
    save_file(final_state, str(tmp_p))
    tmp_p.rename(out_p)
    mb = out_p.stat().st_size / 1e6
    print(
        f"[train] DONE in {(time.perf_counter()-t_tr)/60:.1f} min | "
        f"best_exp_len={best_exp_len:.3f} (base={m0['exp_len']:.3f}) | saved {out_p} ({mb:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
