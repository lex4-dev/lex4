"""Lexicon v4 — Universal Blackwell (SM121a/SM100) FP8-LUT + Sign-XOR MoE Kernels (v2).

100% model-agnostic across arbitrary (H, I, E, top_k, swiglu_limit) shapes (GLM, DeepSeek, Qwen3-MoE,
Llama-4, OLMoE, Mixtral).

Core Blackwell SM121a hardware design (v2):
  1. Single-pass fused activation prep:
       - `rht128_quant_fp8_block128`: Block-128 RHT + per-128-block FP8 E4M3 quantization in 1 launch
         (applied ONCE to [T, H] before routing — 8x fewer rotations & quantizations!).
       - `swiglu_rht128_quant_fp8_block128`: Fused clamped SwiGLU + Block-128 RHT + FP8 quantization
         between FC1 and FC2 in 1 single pass (zero intermediate activation buffers!).
  2. Tiled K-contiguous `[K//64, N, ...]` weight layouts for 100% DRAM/L2 coalescing (`LDG.128`),
     ZERO shared-memory transposes (`tl.dot(a, tl.trans(b))` -> native `mma.m16n8k32.row.col`),
     and ZERO `tl.permute`:
       - Tier 2.0 (`Sym8D-16`, 16b/8w, 4 KiB FP8 LUT): `codes_u16 [K//64, N, 8]`  (1x uint64 LUT load / 8 weights!)
       - Tier 2.5 (`Sym4D-10`, 10b/4w, 256 B FP8 LUT): `p0_u8 [K//64, N, 16]` + `p1_i32 [K//64, N]` (1x uint32 LUT / 4 weights!)
       - Tier 3.0 (`Sym4D-12`, 12b/4w, 1 KiB FP8 LUT): `p0_u8 [K//64, N, 16]` + `p1_i64 [K//64, N]` (1x uint32 LUT / 4 weights!)
     Scales: `w_scale [K//128, N]` (FP8 E4M3 or FP16, cb_scale pre-folded).
  3. Zero-FP32 branchless uint32/uint64 sign-XOR directly into Blackwell FP8 Tensor Cores:
       `w_u32 = cb_u32[idx] ^ sgn_u32` -> zero-permute `tl.join` -> `tl.float8e4nv` bitcast!
  4. Unified layout serves BOTH:
       - Decode (`T=1` bandwidth-saturated 2D GEMV with `SPLIT_K`; `T=2..128` low-M FP8 Tensor Cores)
       - Prefill (`T=128..4096+` large-tile `K_SUB=64` double-pumped FP8 Tensor Core grouped MoE,
         with in-kernel `sorted_tok` gather for FC1 and fused router-weight epilogue for FC2!).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Exact Tiled Bit-Packing & Reference Unpacking (Bit-Exact Verification)
# ---------------------------------------------------------------------------

def codebook_to_fp8_u8(cb_pos_f32: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Quantize positive-orthant codebook [K_cb, D] FP32 -> (uint8 bit-pattern of float8_e4m3fn, cb_scale)."""
    amax = float(cb_pos_f32.abs().max().clamp_min(1e-8).item())
    cb_scale = amax / 448.0
    cb_fp8 = (cb_pos_f32.abs() / cb_scale).to(torch.float8_e4m3fn)
    return cb_fp8.view(torch.uint8).contiguous(), cb_scale


def codebook_u8_to_packed(cb_u8: torch.Tensor) -> torch.Tensor:
    """View [K_cb, D] uint8 FP8 codebook -> packed 32-bit / 64-bit LUT tensor for Triton/CUDA."""
    D = cb_u8.shape[-1]
    if D == 2:
        # [64, 2] uint8 = 128 B -> [32] int32 (viewed as uint16[64] in CUDA SMEM)
        return cb_u8.contiguous().view(-1).view(torch.int32).contiguous()
    if D == 4:
        return cb_u8.contiguous().view(torch.int32).squeeze(-1).contiguous()
    if D == 8:
        return cb_u8.contiguous().view(torch.int64).squeeze(-1).contiguous()
    raise ValueError(f"Unsupported codebook dim D={D}")


@torch.no_grad()
def pack_sym4d_10(idx_nk4: torch.Tensor, sgn_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Sym4D-10 (2.50 bpw, K=64 4-sign) [N, K] into tiled K-contiguous:
      - `p0_u8`:  [K//64, N, 16] uint8  (16 bytes/row = 1x LDG.128!)
      - `p1_i32`: [K//64, N]     int32  (32 bits = 16x 2-bit (n2, n3) pairs!)
    """
    N, K4 = idx_nk4.shape
    assert K4 % 16 == 0, f"K must be divisible by 64, got K={K4 * 4}"
    K64 = K4 // 16
    neg = (sgn_nk < 0).to(torch.uint8).view(N, K64, 16, 4).permute(1, 0, 2, 3).contiguous()  # [K64, N, 16, 4]
    idx = (idx_nk4.to(torch.uint8) & 0x3F).view(N, K64, 16).permute(1, 0, 2).contiguous()     # [K64, N, 16]
    p0 = (idx | (neg[:, :, :, 0] << 6) | (neg[:, :, :, 1] << 7)).contiguous()                 # [K64, N, 16] uint8
    s23 = (neg[:, :, :, 2] | (neg[:, :, :, 3] << 1)).view(K64, N, 4, 4)                       # 4 bytes x 4 pairs
    p1_b = (
        s23[:, :, :, 0]
        | (s23[:, :, :, 1] << 2)
        | (s23[:, :, :, 2] << 4)
        | (s23[:, :, :, 3] << 6)
    ).contiguous()  # [K64, N, 4] uint8
    p1_i32 = p1_b.view(torch.int32).squeeze(-1).contiguous()                                  # [K64, N] int32
    return p0, p1_i32


@torch.no_grad()
def pack_sym4d_12(idx_nk4: torch.Tensor, sgn_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Sym4D-12 (3.00 bpw, K=256 4-sign) [N, K] into tiled K-contiguous:
      - `p0_u8`:  [K//64, N, 16] uint8  (full 8-bit index 0..255!)
      - `p1_i64`: [K//64, N]     int64  (64 bits = 16x 4-bit sign nibbles!)
    """
    N, K4 = idx_nk4.shape
    assert K4 % 16 == 0, f"K must be divisible by 64, got K={K4 * 4}"
    K64 = K4 // 16
    neg = (sgn_nk < 0).to(torch.uint8).view(N, K64, 16, 4).permute(1, 0, 2, 3).contiguous()
    p0 = idx_nk4.to(torch.uint8).view(N, K64, 16).permute(1, 0, 2).contiguous()               # [K64, N, 16] uint8
    nib = (
        neg[:, :, :, 0]
        | (neg[:, :, :, 1] << 1)
        | (neg[:, :, :, 2] << 2)
        | (neg[:, :, :, 3] << 3)
    ).view(K64, N, 8, 2)
    p1_b = (nib[:, :, :, 0] | (nib[:, :, :, 1] << 4)).contiguous()                            # [K64, N, 8] uint8
    p1_i64 = p1_b.view(torch.int64).squeeze(-1).contiguous()                                  # [K64, N] int64
    return p0, p1_i64


@torch.no_grad()
def pack_sym4d_14(idx_nk4: torch.Tensor, sgn_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack Sym4D-14 (3.50 bpw, K=1024 4-sign, 4 KiB FP8 LUT) [N, K] into tiled K-contiguous:
      - `p0_u8`:  [K//64, N, 16] uint8  (low 8 bits of 10-bit idx)
      - `p1_i64`: [K//64, N]     int64  (16x 4-bit sign nibbles)
      - `p2_i32`: [K//64, N]     int32  (16x 2-bit top bits of 10-bit idx)
    """
    N, K4 = idx_nk4.shape
    assert K4 % 16 == 0, f"K must be divisible by 64, got K={K4 * 4}"
    K64 = K4 // 16
    neg = (sgn_nk < 0).to(torch.uint8).view(N, K64, 16, 4).permute(1, 0, 2, 3).contiguous()
    idx_t = idx_nk4.to(torch.int32).view(N, K64, 16).permute(1, 0, 2).contiguous()
    p0 = (idx_t & 0xFF).to(torch.uint8).contiguous()
    hi2 = ((idx_t >> 8) & 0x3).to(torch.uint8).view(K64, N, 4, 4)
    p2_b = (hi2[:, :, :, 0] | (hi2[:, :, :, 1] << 2) | (hi2[:, :, :, 2] << 4) | (hi2[:, :, :, 3] << 6)).contiguous()
    p2_i32 = p2_b.view(torch.int32).squeeze(-1).contiguous()
    nib = (neg[:, :, :, 0] | (neg[:, :, :, 1] << 1) | (neg[:, :, :, 2] << 2) | (neg[:, :, :, 3] << 3)).view(K64, N, 8, 2)
    p1_b = (nib[:, :, :, 0] | (nib[:, :, :, 1] << 4)).contiguous()
    p1_i64 = p1_b.view(torch.int64).squeeze(-1).contiguous()
    return p0, p1_i64, p2_i32


@torch.no_grad()
def pack_sym2d_8(idx_nk2: torch.Tensor, sgn_nk: torch.Tensor) -> torch.Tensor:
    """Pack Sym2D-8 (4.00 bpw, K=64 2-sign, 128 B FP8 LUT) [N, K] into single tiled plane:
      - `p0_u8`: [K//64, N, 32] uint8  ([idx(0..5) | neg0(6) | neg1(7)], ZERO p1!)
    """
    N, K2 = idx_nk2.shape
    assert K2 % 32 == 0, f"K must be divisible by 64, got K={K2 * 2}"
    K64 = K2 // 32
    neg = (sgn_nk < 0).to(torch.uint8).view(N, K64, 32, 2).permute(1, 0, 2, 3).contiguous()
    idx = (idx_nk2.to(torch.uint8) & 0x3F).view(N, K64, 32).permute(1, 0, 2).contiguous()
    return (idx | (neg[:, :, :, 0] << 6) | (neg[:, :, :, 1] << 7)).contiguous()


@torch.no_grad()
def pack_sym8d_16(idx_nk8: torch.Tensor, sgn_nk: torch.Tensor) -> torch.Tensor:
    """Pack Sym8D-16 (2.00 bpw, K=512 7-sign even-parity) [N, K] into tiled K-contiguous:
      - `codes_u16`: [K//64, N, 8] uint16  (16 bytes/row = 1x LDG.128!)
    """
    N, K8 = idx_nk8.shape
    assert K8 % 8 == 0, f"K must be divisible by 64, got K={K8 * 8}"
    K64 = K8 // 8
    neg = (sgn_nk < 0).to(torch.int32).view(N, K64, 8, 8).permute(1, 0, 2, 3).contiguous()
    s7 = (
        (neg[:, :, :, 0] << 0)
        | (neg[:, :, :, 1] << 1)
        | (neg[:, :, :, 2] << 2)
        | (neg[:, :, :, 3] << 3)
        | (neg[:, :, :, 4] << 4)
        | (neg[:, :, :, 5] << 5)
        | (neg[:, :, :, 6] << 6)
    )
    idx = (idx_nk8.to(torch.int32) & 0x1FF).view(N, K64, 8).permute(1, 0, 2).contiguous()
    return (idx | (s7 << 9)).to(torch.uint16).contiguous()


@torch.no_grad()
def reference_dequant_sym4d_10(p0_u8: torch.Tensor, p1_i32: torch.Tensor, scales_kn: torch.Tensor,
                               cb_u8: torch.Tensor, cb_scale: float) -> torch.Tensor:
    """Exact PyTorch reference dequant for tiled Sym4D-10 -> [N, K] FP32."""
    K64, N, _ = p0_u8.shape
    K = K64 * 64
    p0 = p0_u8.permute(1, 0, 2).to(torch.int32)                  # [N, K64, 16]
    p1_b = p1_i32.unsqueeze(-1).contiguous().view(torch.uint8).permute(1, 0, 2).to(torch.int32)  # [N, K64, 4]
    idx = p0 & 0x3F
    n0 = (p0 >> 6) & 1
    n1 = (p0 >> 7) & 1
    s23 = torch.stack([(p1_b >> (2 * j)) & 3 for j in range(4)], dim=-1).reshape(N, K64, 16)
    n2 = s23 & 1
    n3 = (s23 >> 1) & 1
    negs = torch.stack([n0, n1, n2, n3], dim=-1).to(torch.uint8)  # [N, K64, 16, 4]
    w_u8 = cb_u8.index_select(0, idx.reshape(-1)).reshape(N, K64, 16, 4) ^ (negs << 7)
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(N, K) * cb_scale
    sc = scales_kn.to(torch.float32).unsqueeze(1) if scales_kn.ndim == 1 else scales_kn.t().to(torch.float32).repeat_interleave(128, dim=1)
    return w_f32 * sc


@torch.no_grad()
def reference_dequant_sym4d_12(p0_u8: torch.Tensor, p1_i64: torch.Tensor, scales_kn: torch.Tensor,
                               cb_u8: torch.Tensor, cb_scale: float) -> torch.Tensor:
    """Exact PyTorch reference dequant for tiled Sym4D-12 -> [N, K] FP32."""
    K64, N, _ = p0_u8.shape
    K = K64 * 64
    idx = p0_u8.permute(1, 0, 2).to(torch.int32)                  # [N, K64, 16]
    p1_b = p1_i64.unsqueeze(-1).contiguous().view(torch.uint8).permute(1, 0, 2).to(torch.int32)  # [N, K64, 8]
    nibs = torch.stack([p1_b & 0xF, (p1_b >> 4) & 0xF], dim=-1).reshape(N, K64, 16)
    negs = torch.stack([(nibs >> j) & 1 for j in range(4)], dim=-1).to(torch.uint8)
    w_u8 = cb_u8.index_select(0, idx.reshape(-1)).reshape(N, K64, 16, 4) ^ (negs << 7)
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(N, K) * cb_scale
    sc = scales_kn.to(torch.float32).unsqueeze(1) if scales_kn.ndim == 1 else scales_kn.t().to(torch.float32).repeat_interleave(128, dim=1)
    return w_f32 * sc


@torch.no_grad()
def reference_dequant_sym4d_14(p0_u8: torch.Tensor, p1_i64: torch.Tensor, p2_i32: torch.Tensor,
                               scales_kn: torch.Tensor, cb_u8: torch.Tensor, cb_scale: float) -> torch.Tensor:
    """Exact PyTorch reference dequant for tiled Sym4D-14 (3.50 bpw) -> [N, K] FP32."""
    K64, N, _ = p0_u8.shape
    K = K64 * 64
    lo8 = p0_u8.permute(1, 0, 2).to(torch.int32)
    p2_b = p2_i32.unsqueeze(-1).contiguous().view(torch.uint8).permute(1, 0, 2).to(torch.int32)
    hi2 = torch.stack([(p2_b >> (2 * j)) & 3 for j in range(4)], dim=-1).reshape(N, K64, 16)
    idx = lo8 | (hi2 << 8)
    p1_b = p1_i64.unsqueeze(-1).contiguous().view(torch.uint8).permute(1, 0, 2).to(torch.int32)
    nibs = torch.stack([p1_b & 0xF, (p1_b >> 4) & 0xF], dim=-1).reshape(N, K64, 16)
    negs = torch.stack([(nibs >> j) & 1 for j in range(4)], dim=-1).to(torch.uint8)
    w_u8 = cb_u8.index_select(0, idx.reshape(-1)).reshape(N, K64, 16, 4) ^ (negs << 7)
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(N, K) * cb_scale
    sc = scales_kn.to(torch.float32).unsqueeze(1) if scales_kn.ndim == 1 else scales_kn.t().to(torch.float32).repeat_interleave(128, dim=1)
    return w_f32 * sc


@torch.no_grad()
def reference_dequant_sym2d_8(p0_u8: torch.Tensor, scales_kn: torch.Tensor,
                              cb_u8: torch.Tensor, cb_scale: float) -> torch.Tensor:
    """Exact PyTorch reference dequant for tiled Sym2D-8 (4.00 bpw) -> [N, K] FP32."""
    K64, N, _ = p0_u8.shape
    K = K64 * 64
    p0 = p0_u8.permute(1, 0, 2).to(torch.int32)  # [N, K64, 32]
    idx = p0 & 0x3F
    negs = torch.stack([(p0 >> 6) & 1, (p0 >> 7) & 1], dim=-1).to(torch.uint8)
    w_u8 = cb_u8.index_select(0, idx.reshape(-1)).reshape(N, K64, 32, 2) ^ (negs << 7)
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(N, K) * cb_scale
    sc = scales_kn.to(torch.float32).unsqueeze(1) if scales_kn.ndim == 1 else scales_kn.t().to(torch.float32).repeat_interleave(128, dim=1)
    return w_f32 * sc


@torch.no_grad()
def reference_dequant_sym8d_16(codes_u16: torch.Tensor, scales_kn: torch.Tensor,
                               cb_u8: torch.Tensor, cb_scale: float) -> torch.Tensor:
    """Exact PyTorch reference dequant for tiled Sym8D-16 -> [N, K] FP32."""
    K64, N, _ = codes_u16.shape
    K = K64 * 64
    c = codes_u16.permute(1, 0, 2).to(torch.int32)                # [N, K64, 8]
    idx = c & 0x1FF
    s7 = (c >> 9) & 0x7F
    bits = [(s7 >> j) & 1 for j in range(7)]
    par = bits[0] ^ bits[1] ^ bits[2] ^ bits[3] ^ bits[4] ^ bits[5] ^ bits[6]
    negs = torch.stack(bits + [par], dim=-1).to(torch.uint8)      # [N, K64, 8, 8]
    w_u8 = cb_u8.index_select(0, idx.reshape(-1)).reshape(N, K64, 8, 8) ^ (negs << 7)
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32).reshape(N, K) * cb_scale
    sc = scales_kn.to(torch.float32).unsqueeze(1) if scales_kn.ndim == 1 else scales_kn.t().to(torch.float32).repeat_interleave(128, dim=1)
    return w_f32 * sc


# ---------------------------------------------------------------------------
# 2. Single-Pass Fused Activation Kernels (RHT-128 + Block-128 FP8 + SwiGLU)
# ---------------------------------------------------------------------------

@triton.jit
def _quant_fp8_block128_kernel(
    x_ptr, out_fp8_ptr, out_sc_ptr,
    M, K,
    stride_xm, stride_xk,
    stride_om, stride_ok,
    stride_sm, stride_sk,
    BLOCK_M: tl.constexpr,
):
    """Single-pass per-128-block dynamic FP8 E4M3 quantization of [M, K] BF16 -> [M, K] FP8 + [M, K//128] FP32."""
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_k = pid_b * 128 + tl.arange(0, 128)
    x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk, mask=m_mask[:, None], other=0.0).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-8) / 448.0
    xf = (x / sc[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok, xf, mask=m_mask[:, None])
    tl.store(out_sc_ptr + offs_m * stride_sm + pid_b * stride_sk, sc, mask=m_mask)


@triton.jit
def _rht128_quant_fp8_block128_kernel(
    x_ptr, signs_ptr, h128_ptr, out_fp8_ptr, out_sc_ptr,
    M, K,
    stride_xm, stride_xk,
    stride_om, stride_ok,
    stride_sm, stride_sk,
    HAS_SIGNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-pass fused 1x Shared Block-128 RHT + per-128-block FP8 quantization."""
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_k = pid_b * 128 + tl.arange(0, 128)
    x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk, mask=m_mask[:, None], other=0.0)
    if HAS_SIGNS:
        s = tl.load(signs_ptr + offs_k).to(tl.float32)
        x = (x.to(tl.float32) * s[None, :]).to(tl.bfloat16)
    else:
        x = x.to(tl.bfloat16)
    r = tl.arange(0, 128)
    h = tl.load(h128_ptr + r[:, None] * 128 + r[None, :], eviction_policy="evict_last").to(tl.bfloat16)
    y = tl.dot(x, h, out_dtype=tl.float32)
    sc = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-8) / 448.0
    yf = (y / sc[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok, yf, mask=m_mask[:, None])
    tl.store(out_sc_ptr + offs_m * stride_sm + pid_b * stride_sk, sc, mask=m_mask)


@triton.jit
def _swiglu_rht128_quant_fp8_block128_kernel(
    fc1_ptr, signs_ptr, h128_ptr, out_fp8_ptr, out_sc_ptr,
    M, I,
    stride_fm, stride_fk,
    stride_om, stride_ok,
    stride_sm, stride_sk,
    LIMIT: tl.constexpr,
    HAS_SIGNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-pass fused Clamped SwiGLU + Block-128 RHT + per-128-block FP8 quantization!

    Replaces 11 eager PyTorch ops between FC1 and FC2 with ZERO intermediate DRAM buffers.
    """
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_i = pid_b * 128 + tl.arange(0, 128)

    g = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + offs_i[None, :] * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
    u = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + (I + offs_i[None, :]) * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
    if LIMIT > 0.0:
        g = tl.minimum(g, LIMIT)
        u = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
    mid = (g * tl.sigmoid(g)) * u
    if HAS_SIGNS:
        s = tl.load(signs_ptr + offs_i).to(tl.float32)
        mid = mid * s[None, :]
    mid_bf = mid.to(tl.bfloat16)
    r = tl.arange(0, 128)
    h = tl.load(h128_ptr + r[:, None] * 128 + r[None, :], eviction_policy="evict_last").to(tl.bfloat16)
    y = tl.dot(mid_bf, h, out_dtype=tl.float32)
    sc = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-8) / 448.0
    yf = (y / sc[:, None]).to(tl.float8e4nv)
    tl.store(out_fp8_ptr + offs_m[:, None] * stride_om + offs_i[None, :] * stride_ok, yf, mask=m_mask[:, None])
    tl.store(out_sc_ptr + offs_m * stride_sm + pid_b * stride_sk, sc, mask=m_mask)


def quantize_activations_fp8_block128(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass per-128-block FP8 quantization: [M, K] -> ([M, K] float8_e4m3fn, [M, K//128] float32)."""
    M, K = x_bf16.shape
    assert K % 128 == 0
    out_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    out_sc = torch.empty((M, K // 128), dtype=torch.float32, device=x_bf16.device)
    bm = 16 if M <= 32 else 32
    _quant_fp8_block128_kernel[(triton.cdiv(M, bm), K // 128)](
        x_bf16, out_fp8, out_sc, M, K,
        x_bf16.stride(0), x_bf16.stride(1),
        out_fp8.stride(0), out_fp8.stride(1),
        out_sc.stride(0), out_sc.stride(1),
        BLOCK_M=bm, num_warps=4,
    )
    return out_fp8, out_sc


def rht128_quant_fp8_block128(
    x_bf16: torch.Tensor,
    h128_bf16: torch.Tensor,
    signs_1d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused Block-128 RHT + per-128-block FP8 quantization."""
    M, K = x_bf16.shape
    assert K % 128 == 0
    out_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    out_sc = torch.empty((M, K // 128), dtype=torch.float32, device=x_bf16.device)
    bm = 16 if M <= 32 else (32 if M <= 512 else 64)
    s_ptr = signs_1d if signs_1d is not None else x_bf16
    _rht128_quant_fp8_block128_kernel[(triton.cdiv(M, bm), K // 128)](
        x_bf16, s_ptr, h128_bf16, out_fp8, out_sc, M, K,
        x_bf16.stride(0), x_bf16.stride(1),
        out_fp8.stride(0), out_fp8.stride(1),
        out_sc.stride(0), out_sc.stride(1),
        HAS_SIGNS=(signs_1d is not None),
        BLOCK_M=bm, num_warps=4,
    )
    return out_fp8, out_sc


def swiglu_rht128_quant_fp8_block128(
    fc1_bf16: torch.Tensor,
    h128_bf16: torch.Tensor,
    *,
    signs_1d: torch.Tensor | None = None,
    limit: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused Clamped SwiGLU + Block-128 RHT + per-128-block FP8 quantization."""
    M, two_I = fc1_bf16.shape
    I = two_I // 2
    assert I % 128 == 0
    out_fp8 = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=fc1_bf16.device)
    out_sc = torch.empty((M, I // 128), dtype=torch.float32, device=fc1_bf16.device)
    bm = 16 if M <= 64 else (32 if M <= 512 else 64)
    s_ptr = signs_1d if signs_1d is not None else fc1_bf16
    _swiglu_rht128_quant_fp8_block128_kernel[(triton.cdiv(M, bm), I // 128)](
        fc1_bf16, s_ptr, h128_bf16, out_fp8, out_sc, M, I,
        fc1_bf16.stride(0), fc1_bf16.stride(1),
        out_fp8.stride(0), out_fp8.stride(1),
        out_sc.stride(0), out_sc.stride(1),
        LIMIT=float(limit),
        HAS_SIGNS=(signs_1d is not None),
        BLOCK_M=bm, num_warps=4,
    )
    return out_fp8, out_sc


@triton.jit
def _quant_fp8_per_row_kernel(
    x_ptr, out_fp8_ptr, out_sc_ptr,
    M, K,
    stride_xm, stride_xk,
    stride_om, stride_ok,
    BLOCK_M: tl.constexpr,
):
    """Per-token dynamic FP8 E4M3 quantization: [M, K] BF16 -> ([M, K] FP8, [M] FP32)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    r = tl.arange(0, 128)
    amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for b in range(0, K // 128):
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + (b * 128 + r[None, :]) * stride_xk, mask=m_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    sc = tl.maximum(amax, 1e-8) / 448.0
    tl.store(out_sc_ptr + offs_m, sc, mask=m_mask)
    inv_sc = 1.0 / sc
    for b in range(0, K // 128):
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + (b * 128 + r[None, :]) * stride_xk, mask=m_mask[:, None], other=0.0).to(tl.float32)
        tl.store(out_fp8_ptr + offs_m[:, None] * stride_om + (b * 128 + r[None, :]) * stride_ok, (x * inv_sc[:, None]).to(tl.float8e4nv), mask=m_mask[:, None])


@triton.jit
def _rht128_quant_fp8_per_row_kernel(
    x_ptr, signs_ptr, h128_ptr, out_fp8_ptr, out_sc_ptr,
    M, K,
    stride_xm, stride_xk,
    stride_om, stride_ok,
    HAS_SIGNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused L2-resident 1-launch Block-128 RHT + per-token FP8 quantization ([M, K] FP8, [M] FP32)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    r = tl.arange(0, 128)
    h = tl.load(h128_ptr + r[:, None] * 128 + r[None, :], eviction_policy="evict_last").to(tl.bfloat16)
    amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for b in range(0, K // 128):
        offs_k = b * 128 + r
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk, mask=m_mask[:, None], other=0.0)
        if HAS_SIGNS:
            s = tl.load(signs_ptr + offs_k, eviction_policy="evict_last").to(tl.float32)
            x = (x.to(tl.float32) * s[None, :]).to(tl.bfloat16)
        else:
            x = x.to(tl.bfloat16)
        y = tl.dot(x, h, out_dtype=tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y), axis=1))
    sc = tl.maximum(amax, 1e-8) / 448.0
    tl.store(out_sc_ptr + offs_m, sc, mask=m_mask)
    inv_sc = 1.0 / sc
    for b in range(0, K // 128):
        offs_k = b * 128 + r
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk, mask=m_mask[:, None], other=0.0)
        if HAS_SIGNS:
            s = tl.load(signs_ptr + offs_k, eviction_policy="evict_last").to(tl.float32)
            x = (x.to(tl.float32) * s[None, :]).to(tl.bfloat16)
        else:
            x = x.to(tl.bfloat16)
        y = tl.dot(x, h, out_dtype=tl.float32)
        tl.store(out_fp8_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok, (y * inv_sc[:, None]).to(tl.float8e4nv), mask=m_mask[:, None])


@triton.jit
def _swiglu_rht128_quant_fp8_per_row_kernel(
    fc1_ptr, signs_ptr, h128_ptr, out_fp8_ptr, out_sc_ptr,
    M, I,
    stride_fm, stride_fk,
    stride_om, stride_ok,
    LIMIT: tl.constexpr,
    HAS_SIGNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Fused L2-resident 1-launch Clamped SwiGLU + Block-128 RHT + per-token FP8 quant (ZERO temp buffer!)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    r = tl.arange(0, 128)
    h = tl.load(h128_ptr + r[:, None] * 128 + r[None, :], eviction_policy="evict_last").to(tl.bfloat16)
    amax = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for b in range(0, I // 128):
        offs_i = b * 128 + r
        g = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + offs_i[None, :] * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
        u = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + (I + offs_i[None, :]) * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if LIMIT > 0.0:
            g = tl.minimum(g, LIMIT)
            u = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
        mid = (g * tl.sigmoid(g)) * u
        if HAS_SIGNS:
            s = tl.load(signs_ptr + offs_i, eviction_policy="evict_last").to(tl.float32)
            mid = mid * s[None, :]
        y = tl.dot(mid.to(tl.bfloat16), h, out_dtype=tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y), axis=1))
    sc = tl.maximum(amax, 1e-8) / 448.0
    tl.store(out_sc_ptr + offs_m, sc, mask=m_mask)
    inv_sc = 1.0 / sc
    for b in range(0, I // 128):
        offs_i = b * 128 + r
        g = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + offs_i[None, :] * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
        u = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + (I + offs_i[None, :]) * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
        if LIMIT > 0.0:
            g = tl.minimum(g, LIMIT)
            u = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
        mid = (g * tl.sigmoid(g)) * u
        if HAS_SIGNS:
            s = tl.load(signs_ptr + offs_i, eviction_policy="evict_last").to(tl.float32)
            mid = mid * s[None, :]
        y = tl.dot(mid.to(tl.bfloat16), h, out_dtype=tl.float32)
        tl.store(out_fp8_ptr + offs_m[:, None] * stride_om + offs_i[None, :] * stride_ok, (y * inv_sc[:, None]).to(tl.float8e4nv), mask=m_mask[:, None])


def quantize_activations_fp8_per_row(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token dynamic FP8 quantization: [M, K] -> ([M, K] float8_e4m3fn, [M] float32)."""
    M, K = x_bf16.shape
    assert K % 128 == 0
    out_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    out_sc = torch.empty((M,), dtype=torch.float32, device=x_bf16.device)
    bm = 16
    _quant_fp8_per_row_kernel[(triton.cdiv(M, bm),)](
        x_bf16, out_fp8, out_sc, M, K,
        x_bf16.stride(0), x_bf16.stride(1),
        out_fp8.stride(0), out_fp8.stride(1),
        BLOCK_M=bm, num_warps=4,
    )
    return out_fp8, out_sc


def rht128_quant_fp8_per_row(
    x_bf16: torch.Tensor,
    h128_bf16: torch.Tensor,
    signs_1d: torch.Tensor | None = None,
    out_fp8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-launch Block-128 RHT + per-token FP8 quantization -> ([M, K] fp8, [M] f32)."""
    M, K = x_bf16.shape
    assert K % 128 == 0
    if out_fp8 is None:
        out_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x_bf16.device)
    if out_sc is None:
        out_sc = torch.empty((M,), dtype=torch.float32, device=x_bf16.device)
    bm = 16
    s_ptr = signs_1d if signs_1d is not None else x_bf16
    _rht128_quant_fp8_per_row_kernel[(triton.cdiv(M, bm),)](
        x_bf16, s_ptr, h128_bf16, out_fp8, out_sc, M, K,
        x_bf16.stride(0), x_bf16.stride(1),
        out_fp8.stride(0), out_fp8.stride(1),
        HAS_SIGNS=(signs_1d is not None),
        BLOCK_M=bm, num_warps=4,
    )
    return out_fp8, out_sc


def swiglu_rht128_quant_fp8_per_row(
    fc1_bf16: torch.Tensor,
    h128_bf16: torch.Tensor,
    *,
    signs_1d: torch.Tensor | None = None,
    limit: float = 10.0,
    out_fp8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-launch Clamped SwiGLU + Block-128 RHT + per-token FP8 quantization -> ([M, I] fp8, [M] f32)."""
    M, two_I = fc1_bf16.shape
    I = two_I // 2
    assert I % 128 == 0
    if out_fp8 is None:
        out_fp8 = torch.empty((M, I), dtype=torch.float8_e4m3fn, device=fc1_bf16.device)
    if out_sc is None:
        out_sc = torch.empty((M,), dtype=torch.float32, device=fc1_bf16.device)
    bm = 16
    s_ptr = signs_1d if signs_1d is not None else fc1_bf16
    _swiglu_rht128_quant_fp8_per_row_kernel[(triton.cdiv(M, bm),)](
        fc1_bf16, s_ptr, h128_bf16, out_fp8, out_sc, M, I,
        fc1_bf16.stride(0), fc1_bf16.stride(1),
        out_fp8.stride(0), out_fp8.stride(1),
        LIMIT=float(limit),
        HAS_SIGNS=(signs_1d is not None),
        BLOCK_M=bm, num_warps=4,
    )
    return out_fp8, out_sc


@triton.jit
def _swiglu_rht128_bf16_kernel(
    fc1_ptr, signs_ptr, h128_ptr, out_bf16_ptr,
    M, I,
    stride_fm, stride_fk,
    stride_om, stride_ok,
    LIMIT: tl.constexpr,
    HAS_SIGNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-pass fused Clamped SwiGLU + Block-128 RHT -> BF16 (used in T<=4 Decode GEMV path)."""
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_i = pid_b * 128 + tl.arange(0, 128)
    g = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + offs_i[None, :] * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
    u = tl.load(fc1_ptr + offs_m[:, None] * stride_fm + (I + offs_i[None, :]) * stride_fk, mask=m_mask[:, None], other=0.0).to(tl.float32)
    if LIMIT > 0.0:
        g = tl.minimum(g, LIMIT)
        u = tl.maximum(tl.minimum(u, LIMIT), -LIMIT)
    mid = (g * tl.sigmoid(g)) * u
    if HAS_SIGNS:
        s = tl.load(signs_ptr + offs_i, eviction_policy="evict_last").to(tl.float32)
        mid = mid * s[None, :]
    r = tl.arange(0, 128)
    h = tl.load(h128_ptr + r[:, None] * 128 + r[None, :], eviction_policy="evict_last").to(tl.bfloat16)
    y = tl.dot(mid.to(tl.bfloat16), h, out_dtype=tl.float32)
    tl.store(out_bf16_ptr + offs_m[:, None] * stride_om + offs_i[None, :] * stride_ok, y.to(tl.bfloat16), mask=m_mask[:, None])


def swiglu_rht128_bf16(
    fc1_in: torch.Tensor,
    h128_bf16: torch.Tensor,
    *,
    signs_1d: torch.Tensor | None = None,
    limit: float = 10.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass fused Clamped SwiGLU + Block-128 RHT -> [M, I] BF16 (accepts FP32 or BF16 input)."""
    M, two_I = fc1_in.shape
    I = two_I // 2
    assert I % 128 == 0
    if out is None:
        out = torch.empty((M, I), dtype=torch.bfloat16, device=fc1_in.device)
    bm = 16 if M <= 64 else 32
    s_ptr = signs_1d if signs_1d is not None else fc1_in
    _swiglu_rht128_bf16_kernel[(triton.cdiv(M, bm), I // 128)](
        fc1_in, s_ptr, h128_bf16, out, M, I,
        fc1_in.stride(0), fc1_in.stride(1),
        out.stride(0), out.stride(1),
        LIMIT=float(limit),
        HAS_SIGNS=(signs_1d is not None),
        BLOCK_M=bm, num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Inline Dequant Helpers (1x uint32/uint64 LUT + Branchless XOR + Zero-Permute Join)
# ---------------------------------------------------------------------------

@triton.jit
def _decode_sym4d10_sub64(
    p0_base, p1_base, cb_u32_ptr,
    k64, offs_n, n_mask,
    stride_p0k64, stride_p0n,
    stride_p1k64, stride_p1n,
    BLOCK_N: tl.constexpr,
):
    """Dequantize [BLOCK_N, 64] FP8 weights for Sym4D-10 (2.50 bpw) with 1x uint32 LUT & ZERO permute."""
    v16 = tl.arange(0, 16)
    p0 = tl.load(
        p0_base + k64 * stride_p0k64 + offs_n[:, None] * stride_p0n + v16[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.uint32)
    p1 = tl.load(
        p1_base + k64 * stride_p1k64 + offs_n * stride_p1n,
        mask=n_mask,
        other=0,
    ).to(tl.uint32, bitcast=True)

    idx = (p0 & 0x3F).to(tl.int32)
    w_u32 = tl.load(cb_u32_ptr + idx, eviction_policy="evict_last").to(tl.uint32, bitcast=True)
    s23 = (p1[:, None] >> (v16[None, :].to(tl.uint32) * 2)) & 3
    sgn_u32 = (
        ((p0 & 0x40) << 1)
        | ((p0 & 0x80) << 8)
        | ((s23 & 1) << 23)
        | ((s23 & 2) << 30)
    )
    w_u32 = w_u32 ^ sgn_u32

    b0 = (w_u32 & 0xFF).to(tl.uint8)
    b1 = ((w_u32 >> 8) & 0xFF).to(tl.uint8)
    b2 = ((w_u32 >> 16) & 0xFF).to(tl.uint8)
    b3 = ((w_u32 >> 24) & 0xFF).to(tl.uint8)
    b_u8 = tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (BLOCK_N, 64))
    return b_u8.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _decode_sym4d12_sub64(
    p0_base, p1_base, cb_u32_ptr,
    k64, offs_n, n_mask,
    stride_p0k64, stride_p0n,
    stride_p1k64, stride_p1n,
    BLOCK_N: tl.constexpr,
):
    """Dequantize [BLOCK_N, 64] FP8 weights for Sym4D-12 (3.00 bpw) with 1x uint32 LUT & ZERO permute."""
    v16 = tl.arange(0, 16)
    idx = tl.load(
        p0_base + k64 * stride_p0k64 + offs_n[:, None] * stride_p0n + v16[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.int32)
    p1 = tl.load(
        p1_base + k64 * stride_p1k64 + offs_n * stride_p1n,
        mask=n_mask,
        other=0,
    ).to(tl.uint64, bitcast=True)

    w_u32 = tl.load(cb_u32_ptr + idx, eviction_policy="evict_last").to(tl.uint32, bitcast=True)
    nib = ((p1[:, None] >> (v16[None, :].to(tl.uint64) * 4)) & 0xF).to(tl.uint32)
    sgn_u32 = (
        ((nib & 1) << 7)
        | ((nib & 2) << 14)
        | ((nib & 4) << 21)
        | ((nib & 8) << 28)
    )
    w_u32 = w_u32 ^ sgn_u32

    b0 = (w_u32 & 0xFF).to(tl.uint8)
    b1 = ((w_u32 >> 8) & 0xFF).to(tl.uint8)
    b2 = ((w_u32 >> 16) & 0xFF).to(tl.uint8)
    b3 = ((w_u32 >> 24) & 0xFF).to(tl.uint8)
    b_u8 = tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (BLOCK_N, 64))
    return b_u8.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _decode_sym8d16_sub64(
    codes_base, cb_u64_ptr,
    k64, offs_n, n_mask,
    stride_ck64, stride_cn,
    BLOCK_N: tl.constexpr,
):
    """Dequantize [BLOCK_N, 64] FP8 weights for Sym8D-16 (2.00 bpw) with 1x uint64 LUT & ZERO permute."""
    v8 = tl.arange(0, 8)
    c16 = tl.load(
        codes_base + k64 * stride_ck64 + offs_n[:, None] * stride_cn + v8[None, :],
        mask=n_mask[:, None],
        other=0,
    ).to(tl.uint32)
    idx = (c16 & 0x1FF).to(tl.int32)
    s7 = (c16 >> 9) & 0x7F
    p = s7 ^ (s7 >> 4)
    p = p ^ (p >> 2)
    p = p ^ (p >> 1)
    s8 = s7 | ((p & 1) << 7)

    lo_sgn = ((s8 & 1) << 7) | ((s8 & 2) << 14) | ((s8 & 4) << 21) | ((s8 & 8) << 28)
    hi_sgn = ((s8 & 16) << 3) | ((s8 & 32) << 10) | ((s8 & 64) << 17) | ((s8 & 128) << 24)

    w_u64 = tl.load(cb_u64_ptr + idx, eviction_policy="evict_last").to(tl.uint64, bitcast=True)
    w_lo = w_u64.to(tl.uint32) ^ lo_sgn
    w_hi = (w_u64 >> 32).to(tl.uint32) ^ hi_sgn

    v0 = (w_lo & 0xFF).to(tl.uint8)
    v1 = ((w_lo >> 8) & 0xFF).to(tl.uint8)
    v2 = ((w_lo >> 16) & 0xFF).to(tl.uint8)
    v3 = ((w_lo >> 24) & 0xFF).to(tl.uint8)
    v4 = (w_hi & 0xFF).to(tl.uint8)
    v5 = ((w_hi >> 8) & 0xFF).to(tl.uint8)
    v6 = ((w_hi >> 16) & 0xFF).to(tl.uint8)
    v7 = ((w_hi >> 24) & 0xFF).to(tl.uint8)

    j0 = tl.join(tl.join(v0, v4), tl.join(v2, v6))
    j1 = tl.join(tl.join(v1, v5), tl.join(v3, v7))
    b_u8 = tl.reshape(tl.join(j0, j1), (BLOCK_N, 64))
    return b_u8.to(tl.float8e4nv, bitcast=True)


# ---------------------------------------------------------------------------
# 4. Single-Matrix Blackwell FP8 Tensor Core GEMMs + Decode GEMV (All 3 Tiers)
# ---------------------------------------------------------------------------

@triton.jit
def _sym4d10_fp8_gemm_v2_kernel(
    a_ptr, a_scale_ptr,       # [M, K] fp8, [M, K//128] f32
    p0_ptr, p1_ptr,           # [K//64, N, 16] u8, [K//64, N] i32
    w_scale_ptr, cb_u32_ptr,  # [K//128, N] fp8/fp16, [64] i32
    out_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_asm, stride_ask,
    stride_p0k64, stride_p0n,
    stride_p1k64, stride_p1n,
    stride_sk, stride_sn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k64_r = tl.arange(0, 64)

    for kg in range(0, K // 128):
        k0 = kg * 128
        a0 = tl.load(a_ptr + offs_m[:, None] * stride_am + (k0 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        b0 = _decode_sym4d10_sub64(p0_ptr, p1_ptr, cb_u32_ptr, kg * 2, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        dot_blk = tl.dot(a0, tl.trans(b0), out_dtype=tl.float32)

        a1 = tl.load(a_ptr + offs_m[:, None] * stride_am + (k0 + 64 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        b1 = _decode_sym4d10_sub64(p0_ptr, p1_ptr, cb_u32_ptr, kg * 2 + 1, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        dot_blk = tl.dot(a1, tl.trans(b1), acc=dot_blk)

        a_sc = tl.load(a_scale_ptr + offs_m * stride_asm + kg * stride_ask, mask=m_mask, other=0.0).to(tl.float32)
        w_sc = tl.load(w_scale_ptr + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc += dot_blk * (a_sc[:, None] * w_sc[None, :])

    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sym4d12_fp8_gemm_v2_kernel(
    a_ptr, a_scale_ptr,
    p0_ptr, p1_ptr,
    w_scale_ptr, cb_u32_ptr,
    out_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_asm, stride_ask,
    stride_p0k64, stride_p0n,
    stride_p1k64, stride_p1n,
    stride_sk, stride_sn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k64_r = tl.arange(0, 64)

    for kg in range(0, K // 128):
        k0 = kg * 128
        a0 = tl.load(a_ptr + offs_m[:, None] * stride_am + (k0 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        b0 = _decode_sym4d12_sub64(p0_ptr, p1_ptr, cb_u32_ptr, kg * 2, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        dot_blk = tl.dot(a0, tl.trans(b0), out_dtype=tl.float32)

        a1 = tl.load(a_ptr + offs_m[:, None] * stride_am + (k0 + 64 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        b1 = _decode_sym4d12_sub64(p0_ptr, p1_ptr, cb_u32_ptr, kg * 2 + 1, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        dot_blk = tl.dot(a1, tl.trans(b1), acc=dot_blk)

        a_sc = tl.load(a_scale_ptr + offs_m * stride_asm + kg * stride_ask, mask=m_mask, other=0.0).to(tl.float32)
        w_sc = tl.load(w_scale_ptr + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc += dot_blk * (a_sc[:, None] * w_sc[None, :])

    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sym8d16_fp8_gemm_v2_kernel(
    a_ptr, a_scale_ptr,
    codes_ptr,
    w_scale_ptr, cb_u64_ptr,
    out_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_asm, stride_ask,
    stride_ck64, stride_cn,
    stride_sk, stride_sn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k64_r = tl.arange(0, 64)

    for kg in range(0, K // 128):
        k0 = kg * 128
        a0 = tl.load(a_ptr + offs_m[:, None] * stride_am + (k0 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        b0 = _decode_sym8d16_sub64(codes_ptr, cb_u64_ptr, kg * 2, offs_n, n_mask, stride_ck64, stride_cn, BLOCK_N)
        dot_blk = tl.dot(a0, tl.trans(b0), out_dtype=tl.float32)

        a1 = tl.load(a_ptr + offs_m[:, None] * stride_am + (k0 + 64 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        b1 = _decode_sym8d16_sub64(codes_ptr, cb_u64_ptr, kg * 2 + 1, offs_n, n_mask, stride_ck64, stride_cn, BLOCK_N)
        dot_blk = tl.dot(a1, tl.trans(b1), acc=dot_blk)

        a_sc = tl.load(a_scale_ptr + offs_m * stride_asm + kg * stride_ask, mask=m_mask, other=0.0).to(tl.float32)
        w_sc = tl.load(w_scale_ptr + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc += dot_blk * (a_sc[:, None] * w_sc[None, :])

    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sym4d10_gemv_m1_v2_kernel(
    a_ptr,                    # [1, K] bf16
    p0_ptr, p1_ptr,           # [K//64, N, 16] u8, [K//64, N] i32
    w_scale_ptr, cb_u32_ptr,  # [K//128, N], [64] i32
    out_ptr,                  # [1, N] bf16
    N, K,
    stride_p0k64, stride_p0n,
    stride_p1k64, stride_p1n,
    stride_sk, stride_sn,
    BLOCK_N: tl.constexpr,
):
    """Coalesced 2D M=1 Decode GEMV on tiled [K//64, N, 16] with 1x uint32 LUT."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    v16 = tl.arange(0, 16)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for kg in range(0, K // 128):
        part = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for sub in tl.static_range(2):
            k64 = kg * 2 + sub
            k0 = k64 * 64
            a0 = tl.load(a_ptr + k0 + v16 * 4 + 0).to(tl.float32)
            a1 = tl.load(a_ptr + k0 + v16 * 4 + 1).to(tl.float32)
            a2 = tl.load(a_ptr + k0 + v16 * 4 + 2).to(tl.float32)
            a3 = tl.load(a_ptr + k0 + v16 * 4 + 3).to(tl.float32)

            p0 = tl.load(p0_ptr + k64 * stride_p0k64 + offs_n[:, None] * stride_p0n + v16[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
            p1 = tl.load(p1_ptr + k64 * stride_p1k64 + offs_n * stride_p1n, mask=n_mask, other=0).to(tl.uint32, bitcast=True)
            idx = (p0 & 0x3F).to(tl.int32)
            s23 = (p1[:, None] >> (v16[None, :].to(tl.uint32) * 2)) & 3
            sgn_u32 = ((p0 & 0x40) << 1) | ((p0 & 0x80) << 8) | ((s23 & 1) << 23) | ((s23 & 2) << 30)
            w_u32 = tl.load(cb_u32_ptr + idx, eviction_policy="evict_last").to(tl.uint32, bitcast=True) ^ sgn_u32

            w0 = (w_u32 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            w1 = ((w_u32 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            w2 = ((w_u32 >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            w3 = ((w_u32 >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32)
            part += tl.sum(w0 * a0[None, :] + w1 * a1[None, :] + w2 * a2[None, :] + w3 * a3[None, :], axis=1)

        w_sc = tl.load(w_scale_ptr + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc += part * w_sc

    tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=n_mask)


# ---------------------------------------------------------------------------
# 5. Grouped Universal MoE Kernels (All 3 Tiers: 2.0 / 2.5 / 3.0 bpw)
# ---------------------------------------------------------------------------

@triton.jit
def _grouped_v4_fp8_moe_kernel(
    a_ptr, a_scale_ptr,       # [M_src, K] fp8, [M_src, K//128] f32
    p0_ptr, p1_ptr,           # Tier 0: p0=codes_u16 [E, K//64, N, 8], p1=unused
                              # Tier 1: p0=[E, K//64, N, 16] u8, p1=[E, K//64, N] i32
                              # Tier 2: p0=[E, K//64, N, 16] u8, p1=[E, K//64, N] i64
    w_scale_ptr,              # [E, K//128, N] fp8/fp16
    cb_packed_ptr,            # Tier 0: [512] i64; Tier 1: [64] i32; Tier 2: [256] i32
    task_e_ptr,               # [num_tasks] i32 local expert index in this tier pool
    task_m0_ptr,              # [num_tasks] i32 start row in sorted tokens
    task_mlen_ptr,            # [num_tasks] i32 rows in this tile (<= BLOCK_M)
    gather_idx_ptr,           # optional [M_tot] i32 token id (FC1 gathers directly from [T, H]!)
    out_w_ptr,                # optional [M_tot] f32 router weight (FC2 fuses multiply into epilogue!)
    out_ptr,                  # [M_tot, N] bf16
    N, K,
    stride_am, stride_ak,
    stride_asm, stride_ask,
    stride_p0e, stride_p0k64, stride_p0n,
    stride_p1e, stride_p1k64, stride_p1n,
    stride_se, stride_sk, stride_sn,
    stride_om, stride_on,
    TIER: tl.constexpr,       # 0 = Sym8D-16 (2.0b), 1 = Sym4D-10 (2.5b), 2 = Sym4D-12 (3.0b)
    GATHER_A: tl.constexpr,
    SCALE_OUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Universal single-launch Grouped Blackwell FP8 Tensor Core MoE GEMM for ALL 3 tiers!

    - Supports `GATHER_A=True` for FC1 (reads `[T, H]` directly from L2 cache -> ZERO `index_select` buffer!).
    - Supports `SCALE_OUT=True` for FC2 (fuses router weight multiply into epilogue -> ZERO `[M_tot, H]` temp!).
    """
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)
    e_id = tl.load(task_e_ptr + pid_t).to(tl.int64)
    m0 = tl.load(task_m0_ptr + pid_t)
    mlen = tl.load(task_mlen_ptr + pid_t)

    offs_out_m = m0 + tl.arange(0, BLOCK_M)
    m_mask = tl.arange(0, BLOCK_M) < mlen
    if GATHER_A:
        offs_a_m = tl.load(gather_idx_ptr + offs_out_m, mask=m_mask, other=0)
    else:
        offs_a_m = offs_out_m

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    p0_e = p0_ptr + e_id * stride_p0e
    p1_e = p1_ptr + e_id * stride_p1e
    ws_e = w_scale_ptr + e_id * stride_se

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k64_r = tl.arange(0, 64)

    for kg in range(0, K // 128):
        k0 = kg * 128
        a0 = tl.load(a_ptr + offs_a_m[:, None] * stride_am + (k0 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        if TIER == 0:
            b0 = _decode_sym8d16_sub64(p0_e, cb_packed_ptr, kg * 2, offs_n, n_mask, stride_p0k64, stride_p0n, BLOCK_N)
        elif TIER == 1:
            b0 = _decode_sym4d10_sub64(p0_e, p1_e, cb_packed_ptr, kg * 2, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        else:
            b0 = _decode_sym4d12_sub64(p0_e, p1_e, cb_packed_ptr, kg * 2, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        dot_blk = tl.dot(a0, tl.trans(b0), out_dtype=tl.float32)

        a1 = tl.load(a_ptr + offs_a_m[:, None] * stride_am + (k0 + 64 + k64_r[None, :]) * stride_ak, mask=m_mask[:, None], other=0.0)
        if TIER == 0:
            b1 = _decode_sym8d16_sub64(p0_e, cb_packed_ptr, kg * 2 + 1, offs_n, n_mask, stride_p0k64, stride_p0n, BLOCK_N)
        elif TIER == 1:
            b1 = _decode_sym4d10_sub64(p0_e, p1_e, cb_packed_ptr, kg * 2 + 1, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        else:
            b1 = _decode_sym4d12_sub64(p0_e, p1_e, cb_packed_ptr, kg * 2 + 1, offs_n, n_mask, stride_p0k64, stride_p0n, stride_p1k64, stride_p1n, BLOCK_N)
        dot_blk = tl.dot(a1, tl.trans(b1), acc=dot_blk)

        a_sc = tl.load(a_scale_ptr + offs_a_m * stride_asm + kg * stride_ask, mask=m_mask, other=0.0).to(tl.float32)
        w_sc = tl.load(ws_e + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc += dot_blk * (a_sc[:, None] * w_sc[None, :])

    if SCALE_OUT:
        ow = tl.load(out_w_ptr + offs_out_m, mask=m_mask, other=0.0).to(tl.float32)
        acc = acc * ow[:, None]

    tl.store(out_ptr + offs_out_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _grouped_v4_decode_m1_kernel(
    a_ptr,                    # [M_src, K] bf16
    p0_ptr, p1_ptr, p2_ptr,
    w_scale_ptr,
    cb_packed_ptr,
    task_e_ptr,
    task_m0_ptr,
    gather_idx_ptr,
    out_w_ptr,
    out_ptr,                  # [M_tot, N] f32 if SPLIT_K > 1 else bf16
    N, K,
    stride_am, stride_ak,
    stride_p0e, stride_p0k64, stride_p0n,
    stride_p1e, stride_p1k64, stride_p1n,
    stride_p2e, stride_p2k64, stride_p2n,
    stride_se, stride_sk, stride_sn,
    stride_om, stride_on,
    TIER: tl.constexpr,       # 0=Sym8D-16, 1=Sym4D-10, 2=Sym4D-12, 3=Sym4D-14, 4=Sym2D-8
    GATHER_A: tl.constexpr,
    SCALE_OUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PER_ROW_SCALE: tl.constexpr = False,
):
    """Single-launch Bandwidth-Saturated 2D Decode GEMV (M=1/expert) for ALL 5 tiers."""
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    e_id = tl.load(task_e_ptr + pid_e).to(tl.int64)
    m_out = tl.load(task_m0_ptr + pid_e)
    m_a = tl.load(gather_idx_ptr + m_out) if GATHER_A else m_out

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    p0_e = p0_ptr + e_id * stride_p0e
    p1_e = p1_ptr + e_id * stride_p1e
    p2_e = p2_ptr + e_id * stride_p2e
    ws_e = w_scale_ptr + e_id * stride_se
    a_row = a_ptr + m_a.to(tl.int64) * stride_am

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    n_groups = K // 128
    g_per_split = n_groups // SPLIT_K
    g_start = pid_k * g_per_split
    g_end = g_start + g_per_split

    if TIER == 0:
        v8 = tl.arange(0, 8)
        for kg in range(g_start, g_end):
            part = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for sub in tl.static_range(2):
                k64 = kg * 2 + sub
                k0 = k64 * 64
                a0 = tl.load(a_row + (k0 + v8 * 8 + 0) * stride_ak).to(tl.float32)
                a1 = tl.load(a_row + (k0 + v8 * 8 + 1) * stride_ak).to(tl.float32)
                a2 = tl.load(a_row + (k0 + v8 * 8 + 2) * stride_ak).to(tl.float32)
                a3 = tl.load(a_row + (k0 + v8 * 8 + 3) * stride_ak).to(tl.float32)
                a4 = tl.load(a_row + (k0 + v8 * 8 + 4) * stride_ak).to(tl.float32)
                a5 = tl.load(a_row + (k0 + v8 * 8 + 5) * stride_ak).to(tl.float32)
                a6 = tl.load(a_row + (k0 + v8 * 8 + 6) * stride_ak).to(tl.float32)
                a7 = tl.load(a_row + (k0 + v8 * 8 + 7) * stride_ak).to(tl.float32)

                c16 = tl.load(p0_e + k64 * stride_p0k64 + offs_n[:, None] * stride_p0n + v8[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
                idx = (c16 & 0x1FF).to(tl.int32)
                s7 = (c16 >> 9) & 0x7F
                p = s7 ^ (s7 >> 4)
                p = p ^ (p >> 2)
                p = p ^ (p >> 1)
                s8 = s7 | ((p & 1) << 7)
                lo_sgn = ((s8 & 1) << 7) | ((s8 & 2) << 14) | ((s8 & 4) << 21) | ((s8 & 8) << 28)
                hi_sgn = ((s8 & 16) << 3) | ((s8 & 32) << 10) | ((s8 & 64) << 17) | ((s8 & 128) << 24)
                w_u64 = tl.load(cb_packed_ptr + idx, eviction_policy="evict_last").to(tl.uint64, bitcast=True)
                w_lo = w_u64.to(tl.uint32) ^ lo_sgn
                w_hi = (w_u64 >> 32).to(tl.uint32) ^ hi_sgn
                s = (
                    (w_lo & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a0[None, :]
                    + ((w_lo >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a1[None, :]
                    + ((w_lo >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a2[None, :]
                    + ((w_lo >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a3[None, :]
                    + (w_hi & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a4[None, :]
                    + ((w_hi >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a5[None, :]
                    + ((w_hi >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a6[None, :]
                    + ((w_hi >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a7[None, :]
                )
                part += tl.sum(s, axis=1)
            if PER_ROW_SCALE:
                acc += part
            else:
                w_sc = tl.load(ws_e + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
                acc += part * w_sc
    elif TIER == 4:
        # Sym2D-8 (4.00 bpw, 128 B LUT): cb_packed_ptr is [64] uint16!
        v32 = tl.arange(0, 32)
        for kg in range(g_start, g_end):
            part = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for sub in tl.static_range(2):
                k64 = kg * 2 + sub
                k0 = k64 * 64
                a0 = tl.load(a_row + (k0 + v32 * 2 + 0) * stride_ak).to(tl.float32)
                a1 = tl.load(a_row + (k0 + v32 * 2 + 1) * stride_ak).to(tl.float32)
                p0 = tl.load(p0_e + k64 * stride_p0k64 + offs_n[:, None] * stride_p0n + v32[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
                idx = (p0 & 0x3F).to(tl.int32)
                sgn16 = ((p0 & 0x40) << 1) | ((p0 & 0x80) << 8)
                w16 = tl.load(cb_packed_ptr + idx, eviction_policy="evict_last").to(tl.uint32) ^ sgn16
                s = (
                    (w16 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a0[None, :]
                    + ((w16 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a1[None, :]
                )
                part += tl.sum(s, axis=1)
            if PER_ROW_SCALE:
                acc += part
            else:
                w_sc = tl.load(ws_e + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
                acc += part * w_sc
    else:
        v16 = tl.arange(0, 16)
        for kg in range(g_start, g_end):
            part = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for sub in tl.static_range(2):
                k64 = kg * 2 + sub
                k0 = k64 * 64
                a0 = tl.load(a_row + (k0 + v16 * 4 + 0) * stride_ak).to(tl.float32)
                a1 = tl.load(a_row + (k0 + v16 * 4 + 1) * stride_ak).to(tl.float32)
                a2 = tl.load(a_row + (k0 + v16 * 4 + 2) * stride_ak).to(tl.float32)
                a3 = tl.load(a_row + (k0 + v16 * 4 + 3) * stride_ak).to(tl.float32)

                p0 = tl.load(p0_e + k64 * stride_p0k64 + offs_n[:, None] * stride_p0n + v16[None, :], mask=n_mask[:, None], other=0).to(tl.uint32)
                if TIER == 1:
                    p1 = tl.load(p1_e + k64 * stride_p1k64 + offs_n * stride_p1n, mask=n_mask, other=0).to(tl.uint32, bitcast=True)
                    idx = (p0 & 0x3F).to(tl.int32)
                    s23 = (p1[:, None] >> (v16[None, :].to(tl.uint32) * 2)) & 3
                    sgn_u32 = ((p0 & 0x40) << 1) | ((p0 & 0x80) << 8) | ((s23 & 1) << 23) | ((s23 & 2) << 30)
                elif TIER == 2:
                    p1 = tl.load(p1_e + k64 * stride_p1k64 + offs_n * stride_p1n, mask=n_mask, other=0).to(tl.uint64, bitcast=True)
                    idx = p0.to(tl.int32)
                    nib = ((p1[:, None] >> (v16[None, :].to(tl.uint64) * 4)) & 0xF).to(tl.uint32)
                    sgn_u32 = ((nib & 1) << 7) | ((nib & 2) << 14) | ((nib & 4) << 21) | ((nib & 8) << 28)
                else:
                    # TIER == 3: Sym4D-14 (3.50 bpw)
                    p1 = tl.load(p1_e + k64 * stride_p1k64 + offs_n * stride_p1n, mask=n_mask, other=0).to(tl.uint64, bitcast=True)
                    p2 = tl.load(p2_e + k64 * stride_p2k64 + offs_n * stride_p2n, mask=n_mask, other=0).to(tl.uint32, bitcast=True)
                    hi2 = ((p2[:, None] >> (v16[None, :].to(tl.uint32) * 2)) & 3).to(tl.int32)
                    idx = p0.to(tl.int32) | (hi2 << 8)
                    nib = ((p1[:, None] >> (v16[None, :].to(tl.uint64) * 4)) & 0xF).to(tl.uint32)
                    sgn_u32 = ((nib & 1) << 7) | ((nib & 2) << 14) | ((nib & 4) << 21) | ((nib & 8) << 28)

                w_u32 = tl.load(cb_packed_ptr + idx, eviction_policy="evict_last").to(tl.uint32, bitcast=True) ^ sgn_u32
                s = (
                    (w_u32 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a0[None, :]
                    + ((w_u32 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a1[None, :]
                    + ((w_u32 >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a2[None, :]
                    + ((w_u32 >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * a3[None, :]
                )
                part += tl.sum(s, axis=1)
            if PER_ROW_SCALE:
                acc += part
            else:
                w_sc = tl.load(ws_e + kg * stride_sk + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
                acc += part * w_sc

    if PER_ROW_SCALE:
        w_sc = tl.load(ws_e + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc * w_sc

    if SCALE_OUT:
        ow = tl.load(out_w_ptr + m_out).to(tl.float32)
        acc = acc * ow

    out_row = out_ptr + m_out.to(tl.int64) * stride_om + offs_n * stride_on
    if SPLIT_K == 1:
        tl.store(out_row, acc.to(tl.bfloat16), mask=n_mask)
    else:
        tl.atomic_add(out_row, acc, mask=n_mask)


# ---------------------------------------------------------------------------
# 6. Clean Python Dispatchers (Single-Matrix & Grouped MoE)
# ---------------------------------------------------------------------------

def sym4d10_fp8_matmul(
    x_bf16: torch.Tensor,
    p0_u8: torch.Tensor,
    p1_i32: torch.Tensor,
    w_scale_folded: torch.Tensor,
    cb_u32: torch.Tensor,
    *,
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int = 3,
) -> torch.Tensor:
    """Native Blackwell FP8 Tensor Core GEMM for tiled Sym4D-10 (2.50 bpw)."""
    M, K = x_bf16.shape
    N = p0_u8.shape[1]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_bf16.device)
    if M == 1:
        bn = block_n or 32
        _sym4d10_gemv_m1_v2_kernel[(triton.cdiv(N, bn),)](
            x_bf16, p0_u8, p1_i32, w_scale_folded, cb_u32, out,
            N, K,
            p0_u8.stride(0), p0_u8.stride(1),
            p1_i32.stride(0), p1_i32.stride(1),
            w_scale_folded.stride(0), w_scale_folded.stride(1),
            BLOCK_N=bn, num_warps=4,
        )
        return out
    a_fp8, a_sc = quantize_activations_fp8_block128(x_bf16)
    bm = block_m or (16 if M <= 16 else (32 if M <= 32 else (64 if M <= 64 else 128)))
    bn = block_n or (64 if bm >= 128 else 64)
    nw = num_warps or (8 if bm * bn >= 8192 else 4)
    _sym4d10_fp8_gemm_v2_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
        a_fp8, a_sc, p0_u8, p1_i32, w_scale_folded, cb_u32, out,
        M, N, K,
        a_fp8.stride(0), a_fp8.stride(1),
        a_sc.stride(0), a_sc.stride(1),
        p0_u8.stride(0), p0_u8.stride(1),
        p1_i32.stride(0), p1_i32.stride(1),
        w_scale_folded.stride(0), w_scale_folded.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=num_stages,
    )
    return out


def sym4d12_fp8_matmul(
    x_bf16: torch.Tensor,
    p0_u8: torch.Tensor,
    p1_i64: torch.Tensor,
    w_scale_folded: torch.Tensor,
    cb_u32: torch.Tensor,
    *,
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int = 3,
) -> torch.Tensor:
    """Native Blackwell FP8 Tensor Core GEMM for tiled Sym4D-12 (3.00 bpw)."""
    M, K = x_bf16.shape
    N = p0_u8.shape[1]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_bf16.device)
    a_fp8, a_sc = quantize_activations_fp8_block128(x_bf16)
    bm = block_m or (16 if M <= 16 else (32 if M <= 32 else (64 if M <= 64 else 128)))
    bn = block_n or 64
    nw = num_warps or (8 if bm * bn >= 8192 else 4)
    _sym4d12_fp8_gemm_v2_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
        a_fp8, a_sc, p0_u8, p1_i64, w_scale_folded, cb_u32, out,
        M, N, K,
        a_fp8.stride(0), a_fp8.stride(1),
        a_sc.stride(0), a_sc.stride(1),
        p0_u8.stride(0), p0_u8.stride(1),
        p1_i64.stride(0), p1_i64.stride(1),
        w_scale_folded.stride(0), w_scale_folded.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=num_stages,
    )
    return out


def sym8d16_fp8_matmul(
    x_bf16: torch.Tensor,
    codes_u16: torch.Tensor,
    w_scale_folded: torch.Tensor,
    cb_u64: torch.Tensor,
    *,
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int = 3,
) -> torch.Tensor:
    """Native Blackwell FP8 Tensor Core GEMM for tiled Sym8D-16 (2.00 bpw)."""
    M, K = x_bf16.shape
    N = codes_u16.shape[1]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_bf16.device)
    a_fp8, a_sc = quantize_activations_fp8_block128(x_bf16)
    bm = block_m or (16 if M <= 16 else (32 if M <= 32 else (64 if M <= 64 else 128)))
    bn = block_n or 64
    nw = num_warps or (8 if bm * bn >= 8192 else 4)
    _sym8d16_fp8_gemm_v2_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
        a_fp8, a_sc, codes_u16, w_scale_folded, cb_u64, out,
        M, N, K,
        a_fp8.stride(0), a_fp8.stride(1),
        a_sc.stride(0), a_sc.stride(1),
        codes_u16.stride(0), codes_u16.stride(1),
        w_scale_folded.stride(0), w_scale_folded.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=num_stages,
    )
    return out
