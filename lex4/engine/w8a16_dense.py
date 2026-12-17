"""Online per-channel W8A16/FP8 dense/LM-head/HC/draft acceleration + lossless hot-vocab DFlash2 head.

All optimizations are opt-in via environment variables:
  - `LEX4_W8A16_DENSE=1`       : Quantize dense linear projections, hyper-connections, target LM head,
                                 and DFlash2 draft body online after checkpoint load to compact 8-bit
                                 per-row weights (`W [N, K]` + `scale_f32 [N]`).
  - `LEX4_FP8_PREFILL_DENSE=1` : Store core attention/GDN/shared-expert projections in per-row FP8 E4M3
                                 (`v44_fp8_gemv_coop` on decode `M <= 32`, `torch._scaled_mm` 200-TFLOPS
                                 FP8 Tensor Cores on prefill `M > 32`), while keeping `lm_head`, HC, and
                                 draft projections in symmetric per-row INT8 (`41+ dB` SNR). Default `1`.
  - `LEX4_W8A16_LMHEAD=1|0`    : Toggle INT8 on target `lm_head` (default `1` when W8A16_DENSE=1).
  - `LEX4_W8A16_HC=1|0`        : Toggle INT8 on hyper-connection projections (default `1`).
  - `LEX4_W8A16_DRAFT=1|0`     : Toggle INT8 on DFlash2 draft body projections (default `1`).
  - `LEX4_W8A16_GEMV_MAX_M=32` : Token threshold `M <= max_m` dispatched to zero-alloc cooperative
                                 CUDA decode GEMV (100% CUDA-graph safe).
  - `LEX4_DFLASH_HOT_VOCAB=N`  : Prune ONLY the DFlash2 draft `compute_candidates` head to `N`
                                 highest-frequency BPE merge tokens + all model special tokens
                                 (e.g. `49152` -> 10x less DRAM per draft step, 100% lossless
                                 since target verification always runs over the full vocabulary).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ._env import env_get

_W8_STATE: dict[str, Any] = {
    "hooked": False,
    "ext": None,
    "dequant_buf": None,
    "fp8_act_buf": None,
    "fp8_sc_buf": None,
    "i8_act_buf": None,
    "i8_sc_buf": None,
    "i8_sum32_buf": None,
    "i8_sum16_buf": None,
    "lm2_sum_buf": None,
    "lm2_bval_buf": None,
    "lm2_bidx_buf": None,
    "lm2_top_buf": None,
    "lm50_rmax_buf": None,
    "lm50_bcnt_buf": None,
    "lm50_bids_buf": None,
    "lm50_pin_ids": None,
    "lm50_pin_buf": None,
    "lm50_empty_i32": None,
    "lm51_alive_mask": None,
    "lm51_empty_u8": None,
    "lm51_draft_call": False,
    "lm51_draft_k_max": 64,
    "retired_bufs": [],
}


def _get_ext():
    ext = _W8_STATE["ext"]
    if ext is None:
        from .blackwell_mma import get_blackwell_mma_ext

        ext = get_blackwell_mma_ext()
        _W8_STATE["ext"] = ext
    return ext


def _get_dequant_buf(numel: int, device: torch.device) -> torch.Tensor:
    buf = _W8_STATE["dequant_buf"]
    if buf is None or buf.device != device or buf.numel() < numel:
        if buf is not None:
            _W8_STATE["retired_bufs"].append(buf)
        buf = torch.empty((numel,), dtype=torch.bfloat16, device=device)
        _W8_STATE["dequant_buf"] = buf
    return buf[:numel]


def _get_fp8_act_bufs(m_pad: int, K: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    need = m_pad * K
    abuf = _W8_STATE["fp8_act_buf"]
    if abuf is None or abuf.device != device or abuf.numel() < need:
        if abuf is not None:
            _W8_STATE["retired_bufs"].append(abuf)
        abuf = torch.empty((need,), dtype=torch.float8_e4m3fn, device=device)
        _W8_STATE["fp8_act_buf"] = abuf
    sbuf = _W8_STATE["fp8_sc_buf"]
    if sbuf is None or sbuf.device != device or sbuf.numel() < m_pad:
        if sbuf is not None:
            _W8_STATE["retired_bufs"].append(sbuf)
        sbuf = torch.empty((m_pad,), dtype=torch.float32, device=device)
        _W8_STATE["fp8_sc_buf"] = sbuf
    return abuf[:need].view(m_pad, K), sbuf[:m_pad].view(m_pad, 1)


def _get_i8_act_bufs(m_pad: int, K: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    need = m_pad * K
    abuf = _W8_STATE["i8_act_buf"]
    if abuf is None or abuf.device != device or abuf.numel() < need:
        if abuf is not None:
            _W8_STATE["retired_bufs"].append(abuf)
        abuf = torch.empty((need,), dtype=torch.int8, device=device)
        _W8_STATE["i8_act_buf"] = abuf
    sbuf = _W8_STATE["i8_sc_buf"]
    if sbuf is None or sbuf.device != device or sbuf.numel() < m_pad:
        if sbuf is not None:
            _W8_STATE["retired_bufs"].append(sbuf)
        sbuf = torch.empty((m_pad,), dtype=torch.float32, device=device)
        _W8_STATE["i8_sc_buf"] = sbuf
    return abuf[:need].view(m_pad, K), sbuf[:m_pad]


def _get_i8_sum32_buf(m_pad: int, K32: int, device: torch.device) -> torch.Tensor:
    need = m_pad * K32
    buf = _W8_STATE["i8_sum32_buf"]
    if buf is None or buf.device != device or buf.numel() < need:
        if buf is not None:
            _W8_STATE["retired_bufs"].append(buf)
        buf = torch.empty((need,), dtype=torch.int32, device=device)
        _W8_STATE["i8_sum32_buf"] = buf
    return buf[:need].view(m_pad, K32)


def _get_i8_sum16_buf(m_pad: int, K16: int, device: torch.device) -> torch.Tensor:
    need = m_pad * K16
    buf = _W8_STATE["i8_sum16_buf"]
    if buf is None or buf.device != device or buf.numel() < need:
        if buf is not None:
            _W8_STATE["retired_bufs"].append(buf)
        buf = torch.empty((need,), dtype=torch.int32, device=device)
        _W8_STATE["i8_sum16_buf"] = buf
    return buf[:need].view(m_pad, K16)


def _get_lmhead_2stage_bufs(
    M: int, V: int, k_rescore: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_cands = ((V + 255) // 256) * 8
    m_cap = max(16, M)
    k_cap = max(256, k_rescore)
    sbuf = _W8_STATE["lm2_sum_buf"]
    if sbuf is None or sbuf.device != device or sbuf.numel() < m_cap:
        if sbuf is not None:
            _W8_STATE["retired_bufs"].append(sbuf)
        sbuf = torch.empty((m_cap,), dtype=torch.int32, device=device)
        _W8_STATE["lm2_sum_buf"] = sbuf
    need_c = m_cap * n_cands
    bv = _W8_STATE["lm2_bval_buf"]
    bi = _W8_STATE["lm2_bidx_buf"]
    if bv is None or bv.device != device or bv.numel() < need_c:
        if bv is not None:
            _W8_STATE["retired_bufs"].append(bv)
            _W8_STATE["retired_bufs"].append(bi)
        bv = torch.empty((need_c,), dtype=torch.float32, device=device)
        bi = torch.empty((need_c,), dtype=torch.int32, device=device)
        _W8_STATE["lm2_bval_buf"] = bv
        _W8_STATE["lm2_bidx_buf"] = bi
    need_t = m_cap * k_cap
    tb = _W8_STATE["lm2_top_buf"]
    if tb is None or tb.device != device or tb.numel() < need_t:
        if tb is not None:
            _W8_STATE["retired_bufs"].append(tb)
        tb = torch.empty((need_t,), dtype=torch.int32, device=device)
        _W8_STATE["lm2_top_buf"] = tb
    return (
        sbuf[:M],
        bv[: M * n_cands].view(M, n_cands),
        bi[: M * n_cands].view(M, n_cands),
        tb[: M * k_rescore].view(M, k_rescore),
    )


def _get_lmhead_v50_bufs(
    M: int, k_max: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m_cap = max(16, M)
    k_cap = max(512, k_max)
    sbuf = _W8_STATE["lm2_sum_buf"]
    if sbuf is None or sbuf.device != device or sbuf.numel() < m_cap:
        if sbuf is not None:
            _W8_STATE["retired_bufs"].append(sbuf)
        sbuf = torch.empty((m_cap,), dtype=torch.int32, device=device)
        _W8_STATE["lm2_sum_buf"] = sbuf
    rbuf = _W8_STATE["lm50_rmax_buf"]
    if rbuf is None or rbuf.device != device or rbuf.numel() < m_cap:
        if rbuf is not None:
            _W8_STATE["retired_bufs"].append(rbuf)
        rbuf = torch.empty((m_cap,), dtype=torch.int32, device=device)
        _W8_STATE["lm50_rmax_buf"] = rbuf
    cbuf = _W8_STATE["lm50_bcnt_buf"]
    if cbuf is None or cbuf.device != device or cbuf.numel() < m_cap * 4:
        if cbuf is not None:
            _W8_STATE["retired_bufs"].append(cbuf)
        cbuf = torch.empty((m_cap * 4,), dtype=torch.int32, device=device)
        _W8_STATE["lm50_bcnt_buf"] = cbuf
    need_b = m_cap * 4 * k_cap
    ibuf = _W8_STATE["lm50_bids_buf"]
    if ibuf is None or ibuf.device != device or ibuf.numel() < need_b:
        if ibuf is not None:
            _W8_STATE["retired_bufs"].append(ibuf)
        ibuf = torch.empty((need_b,), dtype=torch.int32, device=device)
        _W8_STATE["lm50_bids_buf"] = ibuf
    ebuf = _W8_STATE["lm50_empty_i32"]
    if ebuf is None or ebuf.device != device:
        ebuf = torch.empty((0,), dtype=torch.int32, device=device)
        _W8_STATE["lm50_empty_i32"] = ebuf
    return (
        sbuf[:M],
        rbuf[:M],
        cbuf[: M * 4].view(M, 4),
        ibuf[: M * 4 * k_max].view(M, 4, k_max),
        ebuf,
    )


def quantize_weight_rht32_q2_row(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """v50 RHT-32 rotated 2-bit `{-3,-1,+1,+3}` screen with 2-pass L2 scale refit (`~9.25 dB` SNR).

    Applies orthogonal block-32 Hadamard rotation `H_32` to every row before 2-bit quantization
    so weight outliers are eliminated and exact `v50_lmhead_2stage_lossless` screening hits
    100.0% top-K recall with zero co-location drops!
    """
    V, K = int(weight.shape[0]), int(weight.shape[1])
    assert (K & 63) == 0, f"quantize_weight_rht32_q2_row requires K % 64 == 0, got {K}"
    dev = weight.device
    h = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
    for _ in range(5):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h32 = (h * (1.0 / (32.0 ** 0.5))).contiguous()

    w_q2 = torch.empty((V, K // 4), dtype=torch.uint8, device=dev)
    w_sc = torch.empty((V,), dtype=torch.float32, device=dev)
    chunk_n = 16384
    for n0 in range(0, V, chunk_n):
        n1 = min(V, n0 + chunk_n)
        cn = n1 - n0
        wf = weight[n0:n1].detach().to(torch.float32).view(cn, K // 32, 32)
        wr = torch.matmul(wf, h32).reshape(cn, K)
        rstd = wr.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        sc = 0.4979 * rstd
        for _ in range(2):
            q2 = torch.clamp(torch.floor(wr / (2.0 * sc) + 2.0), 0.0, 3.0)
            u = 2.0 * q2 - 3.0
            sc = ((wr * u).sum(dim=1, keepdim=True) / u.pow(2).sum(dim=1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-12)
        q2_u8 = torch.clamp(torch.floor(wr / (2.0 * sc) + 2.0), 0.0, 3.0).to(torch.uint8)
        q2v = q2_u8.view(cn, K // 16, 4, 4)
        packed = q2v[:, :, 0, :] | (q2v[:, :, 1, :] << 2) | (q2v[:, :, 2, :] << 4) | (q2v[:, :, 3, :] << 6)
        w_q2[n0:n1] = packed.reshape(cn, K // 4)
        w_sc[n0:n1] = sc.view(-1)
    return w_q2.contiguous(), w_sc.contiguous()


def quantize_weight_2bit_screen(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack uniform 2-bit `{-3, -1, +1, +3}` screen weights `[V, K//4]` uint8 + `sc [V]` fp32.

    Byte layout matches `v47_lmhead_2bit_screen_dp4a_kernel`: each 4-byte uint32 holds 16 weights
    with 2-bit codes `q in {0,1,2,3}` interleaved across the 4 bytes so `(w32 >> 2g) & 0x03030303u`
    aligns directly with `int4` INT8 activations for zero-shift `__dp4a`.
    """
    V, K = int(weight.shape[0]), int(weight.shape[1])
    assert (K & 63) == 0, f"quantize_weight_2bit_screen requires K % 64 == 0, got {K}"
    w_q2 = torch.empty((V, K // 4), dtype=torch.uint8, device=weight.device)
    w_sc = torch.empty((V,), dtype=torch.float32, device=weight.device)
    chunk_n = 16384
    for n0 in range(0, V, chunk_n):
        n1 = min(V, n0 + chunk_n)
        cn = n1 - n0
        wf = weight[n0:n1].detach().to(torch.float32)
        rstd = wf.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        sc = 0.503 * rstd
        q2 = torch.clamp(torch.floor(wf / (2.0 * sc) + 2.0), 0.0, 3.0).to(torch.uint8)
        q2v = q2.view(cn, K // 16, 4, 4)
        packed = q2v[:, :, 0, :] | (q2v[:, :, 1, :] << 2) | (q2v[:, :, 2, :] << 4) | (q2v[:, :, 3, :] << 6)
        w_q2[n0:n1] = packed.reshape(cn, K // 4)
        w_sc[n0:n1] = sc.view(-1)
    return w_q2.contiguous(), w_sc.contiguous()


def quantize_weight_per_channel_i8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization `[N, K]` -> `(w_i8 [N, K], scale_f32 [N])`."""
    wf = weight.detach().to(torch.float32)
    row_max = wf.abs().amax(dim=1)
    scale = (row_max / 127.0).clamp(min=1e-12)
    q = torch.clamp(torch.round(wf / scale.unsqueeze(1)), -127.0, 127.0).to(torch.int8).contiguous()
    return q, scale.to(torch.float32).contiguous()


def quantize_weight_g32_i4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-32 INT4 quantization `[N, K]` -> `(w_q4 [N, K//2] uint8, w_sc [N, K//32] fp16)`.

    Nibble layout matches `v46_w4a8_gemv_dp4a`: within every 8-element sub-group `c0..c7`,
    bytes `0..3` store `(c0..c3 + 8)` in low nibbles and `(c4..c7 + 8)` in high nibbles.
    """
    N, K = int(weight.shape[0]), int(weight.shape[1])
    assert (K & 31) == 0, f"quantize_weight_g32_i4 requires K % 32 == 0, got {K}"
    # Chunk along N to avoid huge float32 peak memory on lm_head [248320, 2048]!
    w_q4 = torch.empty((N, K // 2), dtype=torch.uint8, device=weight.device)
    w_sc = torch.empty((N, K // 32), dtype=torch.float16, device=weight.device)
    chunk_n = 16384
    for n0 in range(0, N, chunk_n):
        n1 = min(N, n0 + chunk_n)
        wf = weight[n0:n1].detach().to(torch.float32).view(n1 - n0, K // 32, 32)
        sc = (wf.abs().amax(dim=-1) / 7.0).clamp(min=1e-12)
        sc_h = sc.to(torch.float16)
        sc_f = sc_h.to(torch.float32).unsqueeze(-1)
        q_s4 = torch.clamp(torch.round(wf / sc_f), -7.0, 7.0)
        q_u4 = (q_s4 + 8.0).to(torch.uint8).view(n1 - n0, K // 8, 2, 4)
        packed = (q_u4[:, :, 0, :] | (q_u4[:, :, 1, :] << 4)).reshape(n1 - n0, K // 2)
        w_q4[n0:n1] = packed
        w_sc[n0:n1] = sc_h
    return w_q4.contiguous(), w_sc.contiguous()


def quantize_weight_asym16_u4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric MSE-clipped group-16 UINT4 quantization `[N, K]` -> `(w_q4 [N, K//2], w_sm [N, K//16, 2])`.

    Achieves `~23.4 dB` SNR on real Qwen4 projections (+4.8 dB over symmetric g32 INT4, +2.7 dB over
    NVFP4) while keeping the exact same zero-shift `__dp4a` inner loop (`w_sm[..., 0]=scale, [..., 1]=min`).
    """
    N, K = int(weight.shape[0]), int(weight.shape[1])
    assert (K & 31) == 0, f"quantize_weight_asym16_u4 requires K % 32 == 0, got {K}"
    w_q4 = torch.empty((N, K // 2), dtype=torch.uint8, device=weight.device)
    w_sm = torch.empty((N, K // 16, 2), dtype=torch.float16, device=weight.device)
    chunk_n = 8192
    for n0 in range(0, N, chunk_n):
        n1 = min(N, n0 + chunk_n)
        cn = n1 - n0
        wf = weight[n0:n1].detach().to(torch.float32).view(cn, K // 16, 16)
        lo = wf.amin(dim=-1, keepdim=True)
        hi = wf.amax(dim=-1, keepdim=True)
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        best_err = torch.full((cn, K // 16, 1), 1e30, dtype=torch.float32, device=weight.device)
        best_lo = lo.clone()
        best_hi = hi.clone()
        for p in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70):
            c_lo = mid - p * half
            c_hi = mid + p * half
            sc = ((c_hi - c_lo) / 15.0).clamp(min=1e-12)
            q = torch.clamp(torch.round((wf - c_lo) / sc), 0.0, 15.0)
            err = (wf - (c_lo + q * sc)).pow(2).mean(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_lo = torch.where(better, c_lo, best_lo)
            best_hi = torch.where(better, c_hi, best_hi)
        sc_h = ((best_hi - best_lo) / 15.0).clamp(min=1e-12).to(torch.float16)
        mn_h = best_lo.to(torch.float16)
        sc_f = sc_h.to(torch.float32)
        mn_f = mn_h.to(torch.float32)
        q_u4 = torch.clamp(torch.round((wf - mn_f) / sc_f.clamp(min=1e-12)), 0.0, 15.0).to(torch.uint8)
        q_u4 = q_u4.view(cn, K // 8, 2, 4)
        w_q4[n0:n1] = (q_u4[:, :, 0, :] | (q_u4[:, :, 1, :] << 4)).reshape(cn, K // 2)
        w_sm[n0:n1, :, 0] = sc_h.squeeze(-1)
        w_sm[n0:n1, :, 1] = mn_h.squeeze(-1)
    return w_q4.contiguous(), w_sm.contiguous()


def quantize_weight_per_channel_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 E4M3 quantization `[N, K]` -> `(w_fp8 [N, K], scale_f32 [N])`."""
    wf = weight.detach().to(torch.float32)
    row_max = wf.abs().amax(dim=1)
    scale = (row_max / 448.0).clamp(min=1e-12)
    q = (wf / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale.to(torch.float32).contiguous()


def quantize_weight_nvfp4_swizzled(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 weight into canonical 128x4-swizzled NVFP4 for `flashinfer.mm_fp4`."""
    import flashinfer

    w = weight.detach().to(torch.bfloat16).contiguous()
    w_gs = ((448.0 * 6.0) / w.abs().amax().float().clamp_min(1e-8)).view(1)
    wq, wsf = flashinfer.fp4_quantize(
        w,
        global_scale=w_gs,
        sf_vec_size=16,
        sf_use_ue8m0=False,
        is_sf_swizzled_layout=True,
    )
    return wq.contiguous(), wsf.contiguous(), w_gs.contiguous()


def w8a16_linear(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_sc: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    gemv_max_m: int = 8,
    int8_mm_max_m: int = 64,
    w_bf16: torch.Tensor | None = None,
    w_pf_fp8: torch.Tensor | None = None,
    w_pf_sc_row: torch.Tensor | None = None,
    w_pf_fp4: torch.Tensor | None = None,
    w_pf_fp4_sf: torch.Tensor | None = None,
    w_pf_fp4_gs: torch.Tensor | None = None,
    fp4_pf_min_m: int = 1024,
    w_q4: torch.Tensor | None = None,
    w_q4_sc: torch.Tensor | None = None,
    w_q2: torch.Tensor | None = None,
    w_q2_sc: torch.Tensor | None = None,
    lm2_mode: str = "v50",
    lm2_max_m: int = 16,
    lm2_k_rescore: int = 512,
    lm2_margin: float = 0.0,
    dp4a_min_m: int = 0,
    pad64_small_m: bool = True,
) -> torch.Tensor:
    """INT8 linear forward:
      - M <= lm2_max_m with w_q2 armed: 2-stage exact LM-head (2-bit DP4A screen + exact W8A16 top-K)
      - M <= gemv_max_m: W4A8 __dp4a GEMV (if w_q4 armed), W8A8 __dp4a GEMV (if dp4a_min_m > 0 and
        M >= dp4a_min_m), or zero-alloc W8A16 CUDA GEMV (exact BF16 activations)
      - gemv_max_m < M <= int8_mm_max_m: 1-pass INT8 quant + torch._int_mm + fused BF16 epilogue (C2/C4/C8!)
      - M > int8_mm_max_m: 200-TFLOPS FP8 _scaled_mm (if w_pf_fp8 kept), exact BF16 (if w_bf16 kept),
        or chunked INT8 dequant + cuBLAS BF16.
    """
    orig_shape = x.shape
    K = int(orig_shape[-1])
    M = int(x.numel() // K) if K > 0 else 0
    N = int(w_i8.shape[0])
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=x.dtype, device=x.device)

    x2 = x.contiguous().view(M, K)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)

    ext = _get_ext()
    if (
        w_q2 is not None
        and w_q2_sc is not None
        and M <= lm2_max_m
        and M <= 16
        and (K & 63) == 0
        and K <= 8192
        and bias is None
    ):
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
        x_i8, x_sc = _get_i8_act_bufs(M, K, x2.device)
        if lm2_mode == "v50" and (hasattr(ext, "v51_lmhead_2stage_lossless") or hasattr(ext, "v50_lmhead_2stage_lossless")):
            x_sum, rmax_ord, band_cnts, band_ids, empty_i32 = _get_lmhead_v50_bufs(M, lm2_k_rescore, x2.device)
            is_draft = bool(_W8_STATE["lm51_draft_call"])
            eff_k = min(lm2_k_rescore, int(_W8_STATE["lm51_draft_k_max"])) if is_draft else lm2_k_rescore
            pin = None if is_draft else _W8_STATE["lm50_pin_ids"]
            pin_arg = (
                pin
                if (pin is not None and pin.device == x2.device and int(pin.numel()) == M)
                else empty_i32
            )
            if hasattr(ext, "v51_lmhead_2stage_lossless"):
                eu8 = _W8_STATE["lm51_empty_u8"]
                if eu8 is None or eu8.device != x2.device:
                    eu8 = torch.empty((0,), dtype=torch.uint8, device=x2.device)
                    _W8_STATE["lm51_empty_u8"] = eu8
                am = None if is_draft else _W8_STATE["lm51_alive_mask"]
                am_arg = (
                    am[:M]
                    if (am is not None and am.device == x2.device and int(am.numel()) >= M)
                    else eu8
                )
                ext.v51_lmhead_2stage_lossless(
                    x2, x_i8, x_sc, x_sum, w_q2, w_q2_sc, w_i8, w_sc,
                    rmax_ord, band_cnts, band_ids, pin_arg, am_arg, out, eff_k,
                    (4.5 if is_draft else 1.5), 4.5, 9.0, 13.5,
                )
            else:
                ext.v50_lmhead_2stage_lossless(
                    x2, x_i8, x_sc, x_sum, w_q2, w_q2_sc, w_i8, w_sc,
                    rmax_ord, band_cnts, band_ids, pin_arg, out, eff_k,
                    (4.5 if is_draft else 1.5), 4.5, 9.0, 13.5,
                )
        else:
            x_sum, blk_val, blk_idx, top_ids = _get_lmhead_2stage_bufs(M, N, lm2_k_rescore, x2.device)
            ext.v47_lmhead_2stage_exact(
                x2, x_i8, x_sc, x_sum, w_q2, w_q2_sc, w_i8, w_sc,
                blk_val, blk_idx, top_ids, out, lm2_k_rescore, float(lm2_margin),
            )
        return out.view(*orig_shape[:-1], N)

    if M <= gemv_max_m and (K & 15) == 0:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
        if w_q4 is not None and w_q4_sc is not None and (K & 31) == 0:
            x_i8, x_sc = _get_i8_act_bufs(M, K, x2.device)
            if w_q4_sc.ndim == 3:
                x_sum16 = _get_i8_sum16_buf(M, K >> 4, x2.device)
                ext.v47_quant_bf16_to_i8_sum16(x2, x_i8, x_sc, x_sum16)
                ext.v47_w4a8_asym16_gemv_dp4a(x_i8, x_sc, x_sum16, w_q4, w_q4_sc, out)
            else:
                x_sum32 = _get_i8_sum32_buf(M, K >> 5, x2.device)
                ext.v46_quant_bf16_to_i8_sum32(x2, x_i8, x_sc, x_sum32)
                ext.v46_w4a8_gemv_dp4a(x_i8, x_sc, x_sum32, w_q4, w_q4_sc, out)
        elif dp4a_min_m > 0 and M >= dp4a_min_m:
            x_i8, x_sc = _get_i8_act_bufs(M, K, x2.device)
            ext.v44_quant_bf16_to_i8_row(x2, x_i8, x_sc)
            ext.v46_w8a8_gemv_dp4a(x_i8, x_sc, w_i8, w_sc, out)
        else:
            ext.v44_w8a16_gemv_coop(x2, w_i8, w_sc, out)
        if bias is not None:
            out.add_(bias)
        return out.view(*orig_shape[:-1], N)

    if w_bf16 is None and M <= int8_mm_max_m and (N & 7) == 0 and (K & 7) == 0:
        m_pad = max(24, (M + 7) & ~7)
        x_i8, x_sc = _get_i8_act_bufs(m_pad, K, x2.device)
        ext.v44_quant_bf16_to_i8_row(x2, x_i8, x_sc)
        o32 = torch._int_mm(x_i8, w_i8.t())
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
        ext.v44_i32_scale_to_bf16(o32, x_sc, w_sc, out)
        if bias is not None:
            out.add_(bias)
        return out.view(*orig_shape[:-1], N)

    if w_pf_fp4 is not None and w_pf_fp4_sf is not None and w_pf_fp4_gs is not None and M >= fp4_pf_min_m and (M & 15) == 0:
        import flashinfer

        a_gs = ((448.0 * 6.0) / x2.abs().amax().float().clamp_min(1e-8)).view(1)
        aq, asf = flashinfer.fp4_quantize(
            x2, global_scale=a_gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True
        )
        alpha = (1.0 / (a_gs * w_pf_fp4_gs)).view(1)
        out = flashinfer.mm_fp4(
            aq, w_pf_fp4.t(), asf, w_pf_fp4_sf.t(), alpha, torch.bfloat16, backend="b12x"
        )
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], N)

    if w_pf_fp8 is not None and w_pf_sc_row is not None:
        m_pad = 64 if (pad64_small_m and M < 64) else ((M + 15) & ~15)
        x_fp8, x_sc = _get_fp8_act_bufs(m_pad, K, x2.device)
        ext.v44_quant_bf16_to_fp8_row(x2, x_fp8, x_sc)
        out = torch._scaled_mm(x_fp8, w_pf_fp8.t(), scale_a=x_sc, scale_b=w_pf_sc_row, out_dtype=torch.bfloat16)
        if m_pad != M or out.shape[1] != N:
            out = out[:M, :N]
        if bias is not None:
            out = out + bias
        return out.view(*orig_shape[:-1], N)

    if w_bf16 is not None:
        return F.linear(x2, w_bf16, bias).view(*orig_shape[:-1], N)

    n_chunk = 16384
    if N <= n_chunk:
        wb = _get_dequant_buf(N * K, x2.device).view(N, K)
        ext.v44_w8a16_dequant_bf16(w_i8, w_sc, wb)
        out = F.linear(x2, wb, bias)
        return out.view(*orig_shape[:-1], N)

    out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
    for n0 in range(0, N, n_chunk):
        n1 = min(N, n0 + n_chunk)
        cn = n1 - n0
        wb = _get_dequant_buf(cn * K, x2.device).view(cn, K)
        ext.v44_w8a16_dequant_bf16(w_i8[n0:n1], w_sc[n0:n1], wb)
        b_slice = bias[n0:n1] if bias is not None else None
        out[:, n0:n1] = F.linear(x2, wb, b_slice)
    return out.view(*orig_shape[:-1], N)


def fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_sc: torch.Tensor,
    w_sc_row: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    gemv_max_m: int = 32,
    pad64_small_m: bool = True,
) -> torch.Tensor:
    """FP8 linear: zero-alloc W8A16 FP8 GEMV for small M, fused zero-pad + 200-TFLOPS torch._scaled_mm."""
    orig_shape = x.shape
    K = int(orig_shape[-1])
    M = int(x.numel() // K) if K > 0 else 0
    N = int(w_fp8.shape[0])
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=x.dtype, device=x.device)

    x2 = x.contiguous().view(M, K)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)

    ext = _get_ext()
    eff_gemv = max(gemv_max_m, 16) if (pad64_small_m and N <= 2048 and K <= 2048) else gemv_max_m

    if M <= eff_gemv and (K & 15) == 0:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
        ext.v44_fp8_gemv_coop(x2, w_fp8, w_sc, out)
        if bias is not None:
            out.add_(bias)
        return out.view(*orig_shape[:-1], N)

    # Fused single-launch zero-pad FP8 row quant + cuBLASLt FP8 Tensor Core GEMM (200 TFLOPS!)
    # On GB10 SM121a, padding 8<=M<64 to m_pad=64 selects cuBLASLt's fast 64xN tile (1.3-1.8x faster than m_pad=16/32!).
    m_pad = 64 if (pad64_small_m and M < 64) else ((M + 15) & ~15)
    x_fp8, x_sc = _get_fp8_act_bufs(m_pad, K, x2.device)
    ext.v44_quant_bf16_to_fp8_row(x2, x_fp8, x_sc)
    out = torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=x_sc, scale_b=w_sc_row, out_dtype=torch.bfloat16)
    if m_pad != M:
        out = out[:M]
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape[:-1], N)


_ATTN_DENSE_TAGS = (
    "linear_attn.in_proj_qkvz",
    "linear_attn.out_proj",
    "self_attn.qkv_proj",
    "self_attn.o_proj",
)
_SHARED_EXPERT_TAGS = (
    "shared_expert.gate_up_proj",
    "shared_expert.down_proj",
)
_CORE_DENSE_TAGS = _ATTN_DENSE_TAGS + _SHARED_EXPERT_TAGS


def _target_quant_kind(
    name: str,
    *,
    enable_hc: bool,
    enable_shared_expert: bool,
    enable_lmhead: bool,
    enable_fp8_dense: bool,
    enable_fp8_hc: bool,
    enable_fp8_lmhead: bool,
) -> str | None:
    if name.startswith("visual.") or ".visual." in name:
        return None
    if ".ple." in name or name.endswith("embed_tokens") or ".embed_tokens" in name:
        return None
    if ".experts." in name or name.endswith(".gate") or name.endswith(".shared_expert_gate"):
        return None
    if "in_proj_ba" in name or "conv1d" in name or "indexer" in name:
        return None
    if name.endswith("lm_head"):
        if not enable_lmhead:
            return None
        return "fp8_head" if enable_fp8_lmhead else "i8_head"
    if "hyper_connection" in name:
        if not enable_hc:
            return None
        return "fp8" if enable_fp8_hc else "i8"
    if any(tag in name for tag in _SHARED_EXPERT_TAGS):
        if not enable_shared_expert:
            return None
        return "fp8" if enable_fp8_dense else "i8"
    if any(tag in name for tag in _ATTN_DENSE_TAGS):
        return "fp8" if enable_fp8_dense else "i8"
    return None


def _should_quantize_draft_linear(name: str) -> bool:
    if "embed_tokens" in name or "lm_head" in name or "candidate_selector" in name:
        return False
    if "conv" in name:
        return False
    return any(
        tag in name
        for tag in (
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.gate_up_proj",
            "mlp.down_proj",
            "model.fc",
        )
    ) or name == "fc"


def _make_method_classes(
    gemv_max_m: int,
    fp8_gemv_max_m: int,
    int8_mm_max_m: int,
    pad64_small_m: bool = True,
    dp4a_min_m: int = 0,
    lm2_mode: str = "v50",
    lm2_max_m: int = 16,
    lm2_k_rescore: int = 512,
    lm2_margin: float = 0.0,
):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    class Lex4W8A16LinearMethod(UnquantizedLinearMethod):
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return w8a16_linear(
                x,
                layer.lex4_w_i8,
                layer.lex4_w_sc,
                bias=bias,
                gemv_max_m=gemv_max_m,
                int8_mm_max_m=int8_mm_max_m,
                w_bf16=getattr(layer, "lex4_w_bf16", None),
                w_pf_fp8=getattr(layer, "lex4_w_pf_fp8", None),
                w_pf_sc_row=getattr(layer, "lex4_w_pf_sc_row", None),
                w_pf_fp4=getattr(layer, "lex4_w_pf_fp4", None),
                w_pf_fp4_sf=getattr(layer, "lex4_w_pf_fp4_sf", None),
                w_pf_fp4_gs=getattr(layer, "lex4_w_pf_fp4_gs", None),
                w_q4=getattr(layer, "lex4_w_q4", None),
                w_q4_sc=getattr(layer, "lex4_w_q4_sc", None),
                dp4a_min_m=dp4a_min_m,
                pad64_small_m=pad64_small_m,
            )

    class Lex4FP8LinearMethod(UnquantizedLinearMethod):
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return fp8_linear(
                x,
                layer.lex4_w_fp8,
                layer.lex4_w_sc,
                layer.lex4_w_sc_row,
                bias=bias,
                gemv_max_m=fp8_gemv_max_m,
                pad64_small_m=pad64_small_m,
            )

    class Lex4W8A16LMHeadMethod(UnquantizedEmbeddingMethod):
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return w8a16_linear(
                x,
                layer.lex4_w_i8,
                layer.lex4_w_sc,
                bias=bias,
                gemv_max_m=min(max(gemv_max_m, 12), 12),
                int8_mm_max_m=max(int8_mm_max_m, 64),
                w_q4=getattr(layer, "lex4_w_q4", None),
                w_q4_sc=getattr(layer, "lex4_w_q4_sc", None),
                w_q2=getattr(layer, "lex4_w_q2", None),
                w_q2_sc=getattr(layer, "lex4_w_q2_sc", None),
                lm2_mode=lm2_mode,
                lm2_max_m=lm2_max_m,
                lm2_k_rescore=lm2_k_rescore,
                lm2_margin=lm2_margin,
                dp4a_min_m=dp4a_min_m,
                pad64_small_m=False,
            )

    class Lex4FP8LMHeadMethod(UnquantizedEmbeddingMethod):
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return fp8_linear(
                x,
                layer.lex4_w_fp8,
                layer.lex4_w_sc,
                layer.lex4_w_sc_row,
                bias=bias,
                gemv_max_m=fp8_gemv_max_m,
                pad64_small_m=pad64_small_m,
            )

    class Lex4LUT4LMHeadMethod(UnquantizedEmbeddingMethod):
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            orig_shape = x.shape
            K = int(orig_shape[-1])
            M = int(x.numel() // K) if K > 0 else 0
            N = int(layer.lex4_w_q4.shape[0])
            if M == 0:
                return torch.empty((*orig_shape[:-1], N), dtype=x.dtype, device=x.device)
            x2 = x.contiguous().view(M, K)
            if x2.dtype != torch.bfloat16:
                x2 = x2.to(torch.bfloat16)
            ext = _get_ext()
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
            ext.v51_lut4_u4_smem_rht32_gemv_coop(x2, layer.lex4_w_q4, layer.lex4_w_q4_sc, out)
            if bias is not None:
                out.add_(bias)
            return out.view(*orig_shape[:-1], N)

    return Lex4W8A16LinearMethod(), Lex4FP8LinearMethod(), Lex4W8A16LMHeadMethod(), Lex4FP8LMHeadMethod(), Lex4LUT4LMHeadMethod()


def _convert_module_to_i8(
    mod: nn.Module,
    method_obj,
    *,
    keep_bf16: bool = False,
    keep_fp8_prefill: bool = False,
    keep_fp4_prefill: bool = False,
    add_q4_decode: bool = False,
    q4_mode: str = "asym16",
    add_q2_screen: bool = False,
    q2_mode: str = "v50",
) -> tuple[int, int]:
    w = getattr(mod, "weight", None)
    if w is None or not w.is_cuda or w.dtype != torch.bfloat16 or w.ndim != 2:
        return 0, 0
    N, K = int(w.shape[0]), int(w.shape[1])
    if N < 64 or K < 128 or (K & 15) != 0:
        return 0, 0
    old_bytes = w.numel() * w.element_size()
    w_i8, w_sc = quantize_weight_per_channel_i8(w)
    new_bytes = w_i8.numel() + w_sc.numel() * 4
    mod.register_buffer("lex4_w_i8", w_i8)
    mod.register_buffer("lex4_w_sc", w_sc)
    if add_q2_screen and (K & 63) == 0 and K <= 8192:
        if q2_mode == "v50":
            w_q2, w_q2_sc = quantize_weight_rht32_q2_row(w)
        else:
            w_q2, w_q2_sc = quantize_weight_2bit_screen(w)
        mod.register_buffer("lex4_w_q2", w_q2)
        mod.register_buffer("lex4_w_q2_sc", w_q2_sc)
        new_bytes += w_q2.numel() + w_q2_sc.numel() * 4
    if add_q4_decode and (K & 31) == 0:
        if q4_mode == "sym32":
            w_q4, w_q4_sc = quantize_weight_g32_i4(w)
        else:
            w_q4, w_q4_sc = quantize_weight_asym16_u4(w)
        mod.register_buffer("lex4_w_q4", w_q4)
        mod.register_buffer("lex4_w_q4_sc", w_q4_sc)
        new_bytes += w_q4.numel() + w_q4_sc.numel() * 2
    if keep_fp4_prefill and (N & 127) == 0 and (K & 127) == 0:
        wq, wsf, wgs = quantize_weight_nvfp4_swizzled(w)
        mod.register_buffer("lex4_w_pf_fp4", wq)
        mod.register_buffer("lex4_w_pf_fp4_sf", wsf)
        mod.register_buffer("lex4_w_pf_fp4_gs", wgs)
        new_bytes += wq.numel() + wsf.numel() + wgs.numel() * 4
    if keep_fp8_prefill:
        w_fp8, w_fsc = quantize_weight_per_channel_fp8(w)
        n_pad = (N + 15) & ~15
        if n_pad != N:
            w_fp8_pad = torch.zeros((n_pad, K), dtype=torch.float8_e4m3fn, device=w.device)
            w_fp8_pad[:N] = w_fp8
            w_fsc_pad = torch.ones((n_pad,), dtype=torch.float32, device=w.device)
            w_fsc_pad[:N] = w_fsc
            w_fp8, w_fsc = w_fp8_pad, w_fsc_pad
        mod.register_buffer("lex4_w_pf_fp8", w_fp8)
        mod.register_buffer("lex4_w_pf_sc_row", w_fsc.view(1, n_pad))
        new_bytes += w_fp8.numel() + w_fsc.numel() * 4
    elif keep_bf16:
        mod.register_buffer("lex4_w_bf16", w.detach())
        new_bytes += old_bytes
    mod._parameters["weight"] = nn.Parameter(
        torch.empty((0, K), dtype=torch.bfloat16, device=w.device), requires_grad=False
    )
    mod.quant_method = method_obj
    return old_bytes, new_bytes


def _convert_module_to_fp8(mod: nn.Module, method_obj) -> tuple[int, int]:
    w = getattr(mod, "weight", None)
    if w is None or not w.is_cuda or w.dtype != torch.bfloat16 or w.ndim != 2:
        return 0, 0
    N, K = int(w.shape[0]), int(w.shape[1])
    if N < 64 or K < 128 or (N & 15) != 0 or (K & 15) != 0:
        return 0, 0
    old_bytes = w.numel() * w.element_size()
    w_fp8, w_sc = quantize_weight_per_channel_fp8(w)
    new_bytes = w_fp8.numel() + w_sc.numel() * 4
    mod.register_buffer("lex4_w_fp8", w_fp8)
    mod.register_buffer("lex4_w_sc", w_sc)
    mod.register_buffer("lex4_w_sc_row", w_sc.view(1, N))
    mod._parameters["weight"] = nn.Parameter(
        torch.empty((0, K), dtype=torch.bfloat16, device=w.device), requires_grad=False
    )
    mod.quant_method = method_obj
    return old_bytes, new_bytes


def _disable_fused_hc_bf16_paths(model: nn.Module) -> int:
    n = 0
    for mod in model.modules():
        if hasattr(mod, "input_mix_weight_down_block_inject") or hasattr(mod, "input_mix_weight_up"):
            for attr in (
                "_use_hc_down_silu",
                "_use_hc_down_silu_sm100",
                "_use_hc_up_gate_mix_tcgen05",
                "_use_hc_up_gate_mix_triton",
                "_use_hc_up_gate_mix_small_m",
            ):
                if hasattr(mod, attr):
                    setattr(mod, attr, False)
            n += 1
    return n


def apply_w8a16_to_models(target_model: nn.Module, draft_model: nn.Module | None = None) -> dict[str, Any]:
    """Apply online 8-bit quantization (FP8 core dense + INT8 HC/LM-head/draft)."""
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    enable_lmhead = env_get("LEX4_W8A16_LMHEAD", "LEXICON_W8A16_LMHEAD", "1") != "0"
    enable_hc = env_get("LEX4_W8A16_HC", "LEXICON_W8A16_HC", "1") != "0"
    enable_shared_expert = env_get("LEX4_W8A16_SHARED_EXPERT", "LEXICON_W8A16_SHARED_EXPERT", "1") != "0"
    enable_draft = env_get("LEX4_W8A16_DRAFT", "LEXICON_W8A16_DRAFT", "1") != "0"
    enable_fp8_dense = env_get("LEX4_FP8_PREFILL_DENSE", "LEXICON_FP8_PREFILL_DENSE", "1") != "0"
    enable_fp8_hc = env_get("LEX4_FP8_HC", "LEXICON_FP8_HC", "0") == "1"
    enable_fp8_lmhead = env_get("LEX4_FP8_LMHEAD", "LEXICON_FP8_LMHEAD", "0") == "1"
    enable_fp8_draft = env_get("LEX4_FP8_DRAFT", "LEXICON_FP8_DRAFT", "1" if enable_fp8_dense else "0") == "1"
    keep_bf16_prefill = env_get("LEX4_PREFILL_DENSE_BF16", "LEXICON_PREFILL_DENSE_BF16", "0") == "1"
    hc_fp8_prefill = env_get("LEX4_HC_FP8_PREFILL", "LEXICON_HC_FP8_PREFILL", "0") == "1"
    keep_bf16_hc_prefill = (
        False if hc_fp8_prefill else env_get("LEX4_PREFILL_HC_BF16", "LEXICON_PREFILL_HC_BF16", "0") == "1"
    )
    keep_fp8_prefill = env_get("LEX4_PREFILL_DENSE_FP8", "LEXICON_PREFILL_DENSE_FP8", "0") == "1"
    keep_fp8_hc_prefill = (
        True if hc_fp8_prefill else env_get("LEX4_PREFILL_HC_FP8", "LEXICON_PREFILL_HC_FP8", "0") == "1"
    )
    gemv_max_m = int(env_get("LEX4_W8A16_GEMV_MAX_M", "LEXICON_W8A16_GEMV_MAX_M", "8"))
    int8_mm_max_m = int(env_get("LEX4_INT8_MM_MAX_M", "LEXICON_INT8_MM_MAX_M", "64"))
    fp8_gemv_max_m = int(env_get("LEX4_FP8_GEMV_MAX_M", "LEXICON_FP8_GEMV_MAX_M", "8"))
    pad64_small_m = env_get("LEX4_FP8_PAD64", "LEXICON_FP8_PAD64", "1") != "0"
    dp4a_min_m = int(
        env_get(
            "LEX4_W8A8_DP4A_MIN_M",
            "LEXICON_W8A8_DP4A_MIN_M",
            "2" if env_get("LEX4_W8A8_DP4A_GEMV", "LEXICON_W8A8_DP4A_GEMV", "0") == "1" else "0",
        )
    )
    w4a8_lmhead = env_get("LEX4_W4A8_LMHEAD", "LEXICON_W4A8_LMHEAD", "0") == "1"
    w4a8_dense_mode = (env_get("LEX4_W4A8_DENSE", "LEXICON_W4A8_DENSE", "0") or "0").strip().lower()
    w4a8_dense = w4a8_dense_mode not in ("0", "false", "off", "none", "")
    w4a8_hc = env_get("LEX4_W4A8_HC", "LEXICON_W4A8_HC", "0") == "1"
    w4a8_draft = env_get("LEX4_W4A8_DRAFT", "LEXICON_W4A8_DRAFT", "0") == "1"
    w4a8_qmode = (env_get("LEX4_W4A8_MODE", "LEXICON_W4A8_MODE", "asym16") or "asym16").strip().lower()
    lmhead_2stage_raw = (env_get("LEX4_LMHEAD_2STAGE", "LEXICON_LMHEAD_2STAGE", "0") or "0").strip().lower()
    lmhead_2stage = lmhead_2stage_raw not in ("0", "false", "off", "none", "")
    lm2_mode = "v47" if lmhead_2stage_raw == "v47" else "v50"
    lm2_max_m = int(env_get("LEX4_LMHEAD_2STAGE_MAX_M", "LEXICON_LMHEAD_2STAGE_MAX_M", "16"))
    lm2_default_k = "512" if lm2_mode == "v50" else "256"
    lm2_k_rescore = int(env_get("LEX4_LMHEAD_2STAGE_K", "LEXICON_LMHEAD_2STAGE_K", lm2_default_k))
    lm2_margin = float(env_get("LEX4_LMHEAD_2STAGE_MARGIN", "LEXICON_LMHEAD_2STAGE_MARGIN", "0.0"))
    qkv_nvfp4_mode = (env_get("LEX4_PREFILL_QKV_NVFP4", "LEXICON_PREFILL_QKV_NVFP4", "0") or "0").strip().lower()
    qkv_nvfp4_prefill = qkv_nvfp4_mode not in ("0", "false", "off", "none", "")

    i8_method, fp8_method, i8_head_method, fp8_head_method, lut4_head_method = _make_method_classes(
        gemv_max_m,
        fp8_gemv_max_m,
        int8_mm_max_m,
        pad64_small_m=pad64_small_m,
        dp4a_min_m=dp4a_min_m,
        lm2_mode=lm2_mode,
        lm2_max_m=lm2_max_m,
        lm2_k_rescore=lm2_k_rescore,
        lm2_margin=lm2_margin,
    )

    if enable_hc:
        _disable_fused_hc_bf16_paths(target_model)

    n_fp8 = 0
    n_i8 = 0
    n_draft = 0
    n_fp8_prefill_users = 0
    n_i8_dequant_users = 0
    old_b = 0
    new_b = 0
    lm_head_ref: nn.Module | None = None
    first_dev: torch.device | None = None

    for name, mod in target_model.named_modules():
        is_lin = isinstance(mod, LinearBase)
        is_head = isinstance(mod, ParallelLMHead)
        if not (is_lin or is_head):
            continue
        if is_head and name.endswith("lm_head"):
            lm_head_ref = mod
        kind = _target_quant_kind(
            name,
            enable_hc=enable_hc,
            enable_shared_expert=enable_shared_expert,
            enable_lmhead=enable_lmhead,
            enable_fp8_dense=enable_fp8_dense,
            enable_fp8_hc=enable_fp8_hc,
            enable_fp8_lmhead=enable_fp8_lmhead,
        )
        if kind is None:
            continue
        if first_dev is None and getattr(mod, "weight", None) is not None and mod.weight.is_cuda:
            first_dev = mod.weight.device
        if kind == "fp8":
            ob, nb = _convert_module_to_fp8(mod, fp8_method)
            if ob > 0:
                n_fp8 += 1
                n_fp8_prefill_users += 1
                old_b += ob
                new_b += nb
        elif kind == "fp8_head":
            ob, nb = _convert_module_to_fp8(mod, fp8_head_method)
            if ob > 0:
                n_fp8 += 1
                n_fp8_prefill_users += 1
                old_b += ob
                new_b += nb
        elif kind == "i8_head":
            ob, nb = _convert_module_to_i8(
                mod,
                i8_head_method,
                add_q4_decode=w4a8_lmhead,
                q4_mode=w4a8_qmode,
                add_q2_screen=lmhead_2stage,
                q2_mode=lm2_mode,
            )
            if ob > 0:
                n_i8 += 1
                if not lmhead_2stage:
                    n_i8_dequant_users += 1
                old_b += ob
                new_b += nb
        else:
            is_core = any(tag in name for tag in _CORE_DENSE_TAGS)
            is_hc = "hyper_connection" in name
            is_gdn_qkv = "linear_attn.in_proj_qkvz" in name
            is_qsa_qkv = "self_attn.qkv_proj" in name
            use_qkv_fp4 = False
            if qkv_nvfp4_prefill and (is_gdn_qkv or is_qsa_qkv):
                if qkv_nvfp4_mode in ("1", "true", "all"):
                    use_qkv_fp4 = True
                elif qkv_nvfp4_mode == "gdn":
                    use_qkv_fp4 = is_gdn_qkv
                elif qkv_nvfp4_mode.startswith("gdn"):
                    try:
                        min_l = int(qkv_nvfp4_mode[3:])
                    except ValueError:
                        min_l = 4
                    parts = name.split(".")
                    l_idx = int(parts[parts.index("layers") + 1]) if "layers" in parts else 0
                    use_qkv_fp4 = is_gdn_qkv and l_idx >= min_l
            use_q4_dense = False
            if w4a8_dense and is_core:
                if w4a8_dense_mode in ("1", "true", "all"):
                    use_q4_dense = True
                elif w4a8_dense_mode == "gdn":
                    use_q4_dense = ("linear_attn." in name) or ("shared_expert." in name)
            ob, nb = _convert_module_to_i8(
                mod,
                i8_method,
                keep_bf16=((keep_bf16_prefill and is_core) or (keep_bf16_hc_prefill and is_hc)),
                keep_fp8_prefill=((keep_fp8_prefill and is_core) or (keep_fp8_hc_prefill and is_hc)),
                keep_fp4_prefill=use_qkv_fp4,
                add_q4_decode=(use_q4_dense or (w4a8_hc and is_hc)),
                q4_mode=w4a8_qmode,
            )
            if ob > 0:
                n_i8 += 1
                if (keep_fp8_prefill and is_core) or (keep_fp8_hc_prefill and is_hc):
                    n_fp8_prefill_users += 1
                if not ((keep_bf16_prefill and is_core) or (keep_bf16_hc_prefill and is_hc) or (keep_fp8_prefill and is_core) or (keep_fp8_hc_prefill and is_hc)):
                    n_i8_dequant_users += 1
                old_b += ob
                new_b += nb

    if draft_model is not None and (enable_draft or enable_lmhead):
        markov_w4 = env_get("LEX4_MARKOV_W4", "LEXICON_MARKOV_W4", "1") != "0"
        _W8_STATE["lm51_draft_k_max"] = int(env_get("LEX4_DSPARK_LMHEAD_KMAX", "LEXICON_DSPARK_LMHEAD_KMAX", "64") or "64")
        if hasattr(draft_model, "compute_draft_logits") and not getattr(draft_model, "_lex4_v51_draft_kmax", False):
            _orig_cdl = draft_model.compute_draft_logits

            def _v51_compute_draft_logits(hidden_states: torch.Tensor, _fn=_orig_cdl) -> torch.Tensor:
                _W8_STATE["lm51_draft_call"] = True
                try:
                    return _fn(hidden_states)
                finally:
                    _W8_STATE["lm51_draft_call"] = False

            draft_model.compute_draft_logits = _v51_compute_draft_logits
            draft_model._lex4_v51_draft_kmax = True
        for name, mod in draft_model.named_modules():
            if isinstance(mod, ParallelLMHead) and name.endswith("markov_w2"):
                if not getattr(mod, "_retain_weight_for_gather", False):
                    w_m = getattr(mod, "weight", None)
                    if (
                        markov_w4
                        and w_m is not None
                        and w_m.is_cuda
                        and w_m.dtype == torch.bfloat16
                        and w_m.ndim == 2
                        and (int(w_m.shape[1]) & 31) == 0
                    ):
                        from .mxfp8_gemv import quantize_weight_rht32_lut4

                        ob = int(w_m.numel() * w_m.element_size())
                        wq4, wsc = quantize_weight_rht32_lut4(w_m)
                        nb = int(wq4.numel() + wsc.numel() * wsc.element_size())
                        mod.register_buffer("lex4_w_q4", wq4)
                        mod.register_buffer("lex4_w_q4_sc", wsc)
                        mod.quant_method = lut4_head_method
                        mod.weight = nn.Parameter(
                            torch.empty((1, 1), dtype=torch.bfloat16, device=wq4.device),
                            requires_grad=False,
                        )
                        n_draft += 1
                        old_b += ob
                        new_b += nb
                    else:
                        ob, nb = _convert_module_to_i8(
                            mod,
                            i8_head_method,
                            add_q4_decode=False,
                            add_q2_screen=False,
                        )
                        if ob > 0:
                            n_draft += 1
                            old_b += ob
                            new_b += nb
                continue
            if not enable_draft or not isinstance(mod, LinearBase):
                continue
            if not _should_quantize_draft_linear(name):
                continue
            if enable_fp8_draft and not w4a8_draft:
                ob, nb = _convert_module_to_fp8(mod, fp8_method)
            else:
                ob, nb = _convert_module_to_i8(
                    mod,
                    i8_method,
                    keep_fp8_prefill=keep_fp8_prefill,
                    add_q4_decode=w4a8_draft,
                    q4_mode=w4a8_qmode,
                )
            if ob > 0:
                n_draft += 1
                if getattr(mod, "lex4_w_pf_fp8", None) is not None or getattr(mod, "lex4_w_fp8", None) is not None:
                    n_fp8_prefill_users += 1
                if getattr(mod, "lex4_w_i8", None) is not None and getattr(mod, "lex4_w_pf_fp8", None) is None and getattr(mod, "lex4_w_bf16", None) is None:
                    n_i8_dequant_users += 1
                old_b += ob
                new_b += nb

    # Pre-allocate fixed-address FP8/INT8 activation scratch ONLY if actual modules use them!
    # Saves +268 MB physical LPDDR5X on DeepSeek-V4.1 where dense linears use mxfp8_gemv / LUT4!
    pf_cap = max(8192, int(env_get("LEX4_PREFILL_CHUNK", "LEXICON_V4_PREFILL_CHUNK", "16384") or "16384"))
    if first_dev is not None and n_fp8_prefill_users > 0:
        _get_fp8_act_bufs(pf_cap, 12288, first_dev)
    if first_dev is not None and (
        n_i8 > 0
        or n_draft > 0
        or lmhead_2stage
    ):
        _get_i8_act_bufs(max(64, (int8_mm_max_m + 7) & ~7), 12288, first_dev)
    if first_dev is not None and (w4a8_lmhead or w4a8_dense or w4a8_hc or w4a8_draft):
        _get_i8_sum32_buf(max(64, (int8_mm_max_m + 7) & ~7), 12288 // 32, first_dev)
        _get_i8_sum16_buf(max(64, (int8_mm_max_m + 7) & ~7), 12288 // 16, first_dev)
    if first_dev is not None and lmhead_2stage and lm_head_ref is not None and hasattr(lm_head_ref, "lex4_w_i8"):
        if lm2_mode == "v50":
            _get_lmhead_v50_bufs(16, lm2_k_rescore, first_dev)
        else:
            _get_lmhead_2stage_bufs(16, int(lm_head_ref.lex4_w_i8.shape[0]), lm2_k_rescore, first_dev)
    if first_dev is not None and n_i8_dequant_users > 0:
        _get_dequant_buf(16384 * 2048, first_dev)

    _get_ext()
    if first_dev is not None and hc_fp8_prefill:
        try:
            from .hc_fast import warmup_hc_fp8_triton

            warmup_hc_fp8_triton(first_dev)
            print("[lexicon_v4] pre-warmed hc_up_gate_mix_fp8 Triton kernel", flush=True)
        except Exception as _exc:
            print(f"[lexicon_v4] hc_up_gate_mix_fp8 warmup skipped: {_exc}", flush=True)
    if first_dev is not None and env_get("LEX4_QSA_GROUPED_PREFILL", "LEXICON_QSA_GROUPED_PREFILL", "0") == "1":
        try:
            from .qsa_grouped import warmup_qsa_grouped_triton

            warmup_qsa_grouped_triton(first_dev)
            print("[lexicon_v4] pre-warmed qsa_grouped_fp8_prefill Triton kernel", flush=True)
        except Exception as _exc:
            print(f"[lexicon_v4] qsa_grouped_fp8_prefill warmup skipped: {_exc}", flush=True)
    if (
        first_dev is not None
        and not hc_fp8_prefill
        and env_get("LEX4_SM121_HC_FUSED", "LEXICON_SM121_HC_FUSED", "0") == "1"
    ):
        try:
            from vllm.models.qwen4_exp.nvidia.ops import hc as _hc_ops

            for _m in target_model.modules():
                _up = getattr(_m, "input_mix_weight_up", None)
                _wb = getattr(_up, "lex4_w_bf16", None) if _up is not None else None
                if _wb is None and _up is not None:
                    _wb = getattr(_up, "weight", None)
                if _wb is not None and _wb.numel() > 0 and _wb.dtype == torch.bfloat16:
                    _n, _k = int(_wb.shape[0]), int(_wb.shape[1])
                    if _hc_ops.hc_up_gate_mix_triton_supported(_wb, getattr(_m, "hc_count", 4)):
                        for _wm in (24, 32, 40, 64, 512, 8192):
                            _lr = torch.zeros((_wm, _k), dtype=torch.bfloat16, device=_wb.device)
                            _xn = torch.zeros((_wm, _n), dtype=torch.bfloat16, device=_wb.device)
                            _hc_ops.hc_up_gate_mix_triton(_lr, _xn, _wb)
                        torch.cuda.synchronize()
                        print("[lexicon_v4] pre-warmed hc_up_gate_mix_triton for M=24/32/40/64/512/8192", flush=True)
                    break
        except Exception as _exc:
            print(f"[lexicon_v4] hc_up_gate_mix_triton warmup skipped: {_exc}", flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    saved_gb = (old_b - new_b) / 1e9
    print(
        f"[lexicon_v4] online 8-bit dense armed: {n_fp8} FP8 + {n_i8} INT8 target + {n_draft} draft "
        f"({old_b / 1e9:.2f} GB -> {new_b / 1e9:.2f} GB, saved {saved_gb:.2f} GB, "
        f"i8_gemv<={gemv_max_m}, dp4a>={dp4a_min_m}, "
        f"w4a8=[head:{int(w4a8_lmhead)},dense:{int(w4a8_dense)},hc:{int(w4a8_hc)},draft:{int(w4a8_draft)},mode:{w4a8_qmode}], "
        f"lm2stage={int(lmhead_2stage)}({lm2_mode},k={lm2_k_rescore},m<={lm2_max_m}), "
        f"i8_mm<={int8_mm_max_m}, fp8_gemv<={fp8_gemv_max_m}, "
        f"bf16_pf={int(keep_bf16_prefill)}, fp8_pf={int(keep_fp8_prefill)}, fp8_hc_pf={int(keep_fp8_hc_prefill)})",
        flush=True,
    )
    return {
        "n_fp8": n_fp8,
        "n_i8": n_i8,
        "n_draft": n_draft,
        "old_bytes": old_b,
        "new_bytes": new_b,
        "lm_head": lm_head_ref,
    }


def _build_hot_vocab_ids(model_path: str, vocab_size: int, hot_n: int, mask_token_id: int | None) -> list[int]:
    special: set[int] = set()
    tc_path = Path(model_path) / "tokenizer_config.json"
    if tc_path.is_file():
        try:
            tc = json.loads(tc_path.read_text())
            for k in (tc.get("added_tokens_decoder") or {}).keys():
                tid = int(k)
                if 0 <= tid < vocab_size:
                    special.add(tid)
        except Exception:
            pass
    if mask_token_id is not None and 0 <= int(mask_token_id) < vocab_size:
        special.add(int(mask_token_id))
    high_special = sorted(t for t in special if t >= hot_n)
    n_base = hot_n - len(high_special)
    if n_base < 1024:
        n_base = hot_n
        high_special = []
    ids = list(range(n_base)) + high_special
    assert len(ids) == hot_n
    return ids


def install_dflash_hot_vocab_head(
    draft_model: nn.Module,
    model_path: str,
    hot_n: int,
    gemv_max_m: int = 8,
) -> bool:
    """Install lossless hot-vocab 8-bit candidate projection on DFlash2Qwen3ForCausalLM."""
    lm_head = getattr(draft_model, "lm_head", None)
    if lm_head is None or not hasattr(draft_model, "compute_candidates"):
        return False

    has_fp8 = hasattr(lm_head, "lex4_w_fp8") and hasattr(lm_head, "lex4_w_sc")
    has_i8 = hasattr(lm_head, "lex4_w_i8") and hasattr(lm_head, "lex4_w_sc")
    if has_fp8:
        full_v, K = int(lm_head.lex4_w_fp8.shape[0]), int(lm_head.lex4_w_fp8.shape[1])
        dev = lm_head.lex4_w_fp8.device
    elif has_i8:
        full_v, K = int(lm_head.lex4_w_i8.shape[0]), int(lm_head.lex4_w_i8.shape[1])
        dev = lm_head.lex4_w_i8.device
    else:
        w = getattr(lm_head, "weight", None)
        if w is None or w.ndim != 2 or not w.is_cuda:
            return False
        full_v, K = int(w.shape[0]), int(w.shape[1])
        dev = w.device

    if hot_n <= 0 or hot_n >= full_v or (K & 15) != 0:
        return False

    dflash_cfg = getattr(getattr(draft_model, "config", None), "dflash_config", None) or {}
    mask_id = dflash_cfg.get("mask_token_id")
    scale_mult = float(dflash_cfg.get("output_multiplier", 1.0))
    softcap = float(dflash_cfg.get("final_logit_softcapping") or 0.0)
    top_k = int(draft_model.model.candidate_selector.top_k)

    hot_ids_list = _build_hot_vocab_ids(model_path, full_v, hot_n, mask_id)
    hot_ids = torch.tensor(hot_ids_list, dtype=torch.int64, device=dev)
    draft_model.register_buffer("_lex4_hot_ids", hot_ids)

    if has_fp8:
        w_hot_fp8 = lm_head.lex4_w_fp8.index_select(0, hot_ids).contiguous()
        w_hot_sc = lm_head.lex4_w_sc.index_select(0, hot_ids).contiguous()
        draft_model.register_buffer("_lex4_hot_w_fp8", w_hot_fp8)
        draft_model.register_buffer("_lex4_hot_w_sc", w_hot_sc)
        draft_model.register_buffer("_lex4_hot_w_sc_row", w_hot_sc.view(1, hot_n))
        _get_fp8_act_bufs(8192, 8192, dev)
        hot_bytes = w_hot_fp8.numel()
        use_fp8 = True
    elif has_i8:
        # Lossless draft-only head: convert hot slice to FP8 so M=12..24 uses 220+ GB/s _scaled_mm!
        w_slice_bf16 = (lm_head.lex4_w_i8.index_select(0, hot_ids).float() * lm_head.lex4_w_sc.index_select(0, hot_ids).unsqueeze(1)).to(torch.bfloat16)
        w_hot_fp8, w_hot_sc = quantize_weight_per_channel_fp8(w_slice_bf16)
        draft_model.register_buffer("_lex4_hot_w_fp8", w_hot_fp8)
        draft_model.register_buffer("_lex4_hot_w_sc", w_hot_sc)
        draft_model.register_buffer("_lex4_hot_w_sc_row", w_hot_sc.view(1, hot_n))
        _get_fp8_act_bufs(8192, 8192, dev)
        hot_bytes = w_hot_fp8.numel()
        use_fp8 = True
    else:
        w_slice = lm_head.weight.index_select(0, hot_ids)
        w_hot_fp8, w_hot_sc = quantize_weight_per_channel_fp8(w_slice)
        draft_model.register_buffer("_lex4_hot_w_fp8", w_hot_fp8)
        draft_model.register_buffer("_lex4_hot_w_sc", w_hot_sc)
        draft_model.register_buffer("_lex4_hot_w_sc_row", w_hot_sc.view(1, hot_n))
        _get_fp8_act_bufs(8192, 8192, dev)
        hot_bytes = w_hot_fp8.numel()
        use_fp8 = True

    def _hot_compute_candidates(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if use_fp8:
            logits = fp8_linear(
                hidden_states,
                draft_model._lex4_hot_w_fp8,
                draft_model._lex4_hot_w_sc,
                draft_model._lex4_hot_w_sc_row,
                gemv_max_m=gemv_max_m,
                pad64_small_m=env_get("LEX4_FP8_PAD64", "LEXICON_FP8_PAD64", "1") != "0",
            )
        else:
            logits = w8a16_linear(
                hidden_states, draft_model._lex4_hot_w_i8, draft_model._lex4_hot_w_sc, gemv_max_m=gemv_max_m
            )
        vals, local_idx = torch.topk(logits, k=top_k, dim=-1, largest=True, sorted=True)
        vals_f = vals.to(torch.float32)
        if scale_mult != 1.0:
            vals_f = vals_f * scale_mult
        if softcap > 0.0:
            vals_f = torch.tanh(vals_f / softcap) * softcap
        cand_ids = draft_model._lex4_hot_ids[local_idx]
        return cand_ids, vals_f

    draft_model.compute_candidates = _hot_compute_candidates
    kind_s = "FP8" if use_fp8 else "INT8"
    print(
        f"[lexicon_v4] DFlash2 lossless hot-vocab {kind_s} draft head armed: "
        f"{hot_n:,} / {full_v:,} tokens ({hot_bytes / 1e6:.1f} MB vs {full_v * K * 2 / 1e6:.1f} MB BF16, top_k={top_k})",
        flush=True,
    )
    return True


def install_post_load_hooks() -> None:
    """Hook GPUModelRunner.load_model to apply W8A16/FP8 + hot-vocab DFlash2 head before KV profiling."""
    if _W8_STATE["hooked"]:
        return
    enable_w8 = env_get("LEX4_W8A16_DENSE", "LEXICON_W8A16_DENSE", "0") == "1"
    hot_vocab = int(env_get("LEX4_DFLASH_HOT_VOCAB", "LEXICON_DFLASH_HOT_VOCAB", "0") or "0")
    if not enable_w8 and hot_vocab <= 0:
        return

    try:
        from vllm.v1.worker.gpu import model_runner as _mr
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: could not hook GPUModelRunner for W8A16: {exc}", flush=True)
        return

    if getattr(_mr.GPUModelRunner, "_lex4_w8a16_hook", False):
        _W8_STATE["hooked"] = True
        return

    _orig_load_model = _mr.GPUModelRunner.load_model

    def _v4_load_model(self_mr, *args, **kwargs):
        res = _orig_load_model(self_mr, *args, **kwargs)
        target_model = getattr(self_mr, "model", None)
        spec = getattr(self_mr, "speculator", None)
        draft_model = getattr(spec, "model", None) if spec is not None else None
        if target_model is not None and enable_w8:
            apply_w8a16_to_models(target_model, draft_model)
        if draft_model is not None and hot_vocab > 0:
            model_path = str(self_mr.vllm_config.model_config.model)
            fp8_gm = int(env_get("LEX4_FP8_GEMV_MAX_M", "LEXICON_FP8_GEMV_MAX_M", "8"))
            install_dflash_hot_vocab_head(draft_model, model_path, hot_vocab, gemv_max_m=fp8_gm)
        return res

    _mr.GPUModelRunner.load_model = _v4_load_model

    # v50.1 T > 0 RejectionSampler exactness pin guard: unconditionally exact-W8A16-rescore
    # each speculative verification row's drafted token `input_ids[logits_indices[i + 1]]` (+1 row, ~1.5 us)
    # so `p_target(d) / q_draft(d)` is 100.000% exact even under flat-entropy / extreme T > 0.
    lm2_raw = (env_get("LEX4_LMHEAD_2STAGE", "LEXICON_LMHEAD_2STAGE", "0") or "0").strip().lower()
    if enable_w8 and lm2_raw not in ("0", "false", "off", "none", "", "v47") and hasattr(_mr.GPUModelRunner, "sample"):
        _orig_sample = _mr.GPUModelRunner.sample
        _pin_max_m = min(16, int(env_get("LEX4_LMHEAD_2STAGE_MAX_M", "LEXICON_LMHEAD_2STAGE_MAX_M", "16")))

        def _v50_sample_with_pin_ids(self_mr, hidden_states, input_batch, grammar_output):
            if (
                getattr(self_mr, "batch_sharder", None) is None
                and int(getattr(input_batch, "num_draft_tokens", 0) or 0) > 0
                and not torch.cuda.is_current_stream_capturing()
            ):
                li = input_batch.logits_indices
                m = int(li.shape[0])
                if 1 <= m <= _pin_max_m:
                    pbuf = _W8_STATE["lm50_pin_buf"]
                    if pbuf is None or pbuf.device != li.device or pbuf.numel() < 16:
                        pbuf = torch.full((16,), -1, dtype=torch.int32, device=li.device)
                        _W8_STATE["lm50_pin_buf"] = pbuf
                    pin = pbuf[:m]
                    if m > 1:
                        t0 = li[: m - 1]
                        t1 = li[1:m]
                        nxt_tok = input_batch.input_ids[t1].to(torch.int32)
                        eim = input_batch.expanded_idx_mapping
                        same_req = (t1 == (t0 + 1)) & (eim[1:m] == eim[: m - 1])
                        pin[: m - 1] = torch.where(same_req, nxt_tok, -1)
                    pin[m - 1] = -1
                    _W8_STATE["lm50_pin_ids"] = pin
                    am_set = False
                    try:
                        from . import early_exit as _ee
                        from . import vllm_plugin as _vp

                        if int(_ee._EE_STATE.get("active_logits_n", 0)) == m:
                            wss = _vp._STATE.get("workspaces") or {}
                            if wss:
                                ws_am = next(iter(wss.values())).alive_mask_buf
                                _W8_STATE["lm51_alive_mask"] = ws_am[li]
                                am_set = True
                    except Exception:
                        pass
                    try:
                        return _orig_sample(self_mr, hidden_states, input_batch, grammar_output)
                    finally:
                        pin.fill_(-1)
                        _W8_STATE["lm50_pin_ids"] = None
                        if am_set:
                            _W8_STATE["lm51_alive_mask"] = None
            return _orig_sample(self_mr, hidden_states, input_batch, grammar_output)

        _mr.GPUModelRunner.sample = _v50_sample_with_pin_ids

    _mr.GPUModelRunner._lex4_w8a16_hook = True
    _W8_STATE["hooked"] = True
