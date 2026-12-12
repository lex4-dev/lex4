"""Lexicon v4 — Portable SM80..SM121a PTX MMA & Trellis-L14 CUDA Kernel Facade.

Delegates CUDA source assembly and per-architecture JIT compilation to the modular
``lex4.engine.cuda_kernels`` package (supporting SM80 A100, SM86 RTX 3090, SM89 RTX 4090,
SM90 H100/H200, SM100 B200, SM120 RTX 5090 / RTX PRO 6000, and SM121a DGX Spark GB10) while
preserving 100% backward-compatible Python entry points.
"""
from __future__ import annotations

import torch

from .cuda_kernels import build_lex4_cuda_ext


def get_blackwell_mma_ext():
    """Return the cached, architecture-specialized Lex4 CUDA extension for the active GPU."""
    return build_lex4_cuda_ext()


def v4_mma_matmul(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    w_sc: torch.Tensor,
    cb_packed: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    cb_scale: float = 1.0,
):
    ext = get_blackwell_mma_ext()
    empty_i32 = torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    empty_f32 = torch.empty(0, dtype=torch.float32, device=a_fp8.device)
    ext.v4_mma_forward(
        a_fp8, a_sc, p0, p1, p2, w_sc, cb_packed,
        empty_i32, empty_i32, empty_i32, empty_i32, empty_i32, empty_f32,
        out, int(tier), int(N), int(K), int(bm), 0, float(cb_scale), False, False, False,
    )
    return out


def v4_mma_grouped_moe(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    w_sc: torch.Tensor,
    cb_packed: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
    cb_scale: float = 1.0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    ext.v4_mma_forward(
        a_fp8, a_sc, p0, p1, p2, w_sc, cb_packed,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), float(cb_scale), bool(gather_a), bool(scale_out), True,
    )
    return out


def v42_trellis_mma_grouped_moe(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    w_sc: torch.Tensor,
    g_lut_u8: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
    g_scale: float = 1.0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    ext.v42_trellis_mma_forward(
        a_fp8, a_sc, p0, w_sc, g_lut_u8,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), float(g_scale), bool(gather_a), bool(scale_out), True,
    )
    return out


def v44_trellis_v3_bf16_mma_grouped_moe(
    a_bf16: torch.Tensor,
    p0: torch.Tensor,
    w_sc: torch.Tensor,
    g_lut_bf16_u16: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 64,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_bf16.device)
    ext.v44_trellis_v3_bf16_mma_forward(
        a_bf16, p0, w_sc, g_lut_bf16_u16,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), bool(gather_a), bool(scale_out), True,
    )
    return out


def v44_trellis_v3_fp8_mma_grouped_moe(
    a_fp8: torch.Tensor,
    a_sc: torch.Tensor,
    p0: torch.Tensor,
    w_sc: torch.Tensor,
    g_lut_u8: torch.Tensor,
    task_e: torch.Tensor,
    task_m0: torch.Tensor,
    task_mlen: torch.Tensor,
    gather_idx: torch.Tensor,
    out_w: torch.Tensor,
    out: torch.Tensor,
    *,
    tier: int,
    N: int,
    K: int,
    bm: int = 128,
    gather_a: bool = False,
    scale_out: bool = False,
    num_tasks: torch.Tensor | None = None,
    max_grid_x: int = 0,
    g_scale: float = 1.0,
):
    if num_tasks is None and task_e.numel() == 0:
        return out
    if num_tasks is not None and max_grid_x <= 0:
        return out
    ext = get_blackwell_mma_ext()
    nt = num_tasks if num_tasks is not None else torch.empty(0, dtype=torch.int32, device=a_fp8.device)
    ext.v44_trellis_v3_fp8_mma_forward(
        a_fp8, a_sc, p0, w_sc, g_lut_u8,
        task_e, task_m0, task_mlen, nt, gather_idx, out_w,
        out, int(tier), int(N), int(K), int(bm), int(max_grid_x), float(g_scale), bool(gather_a), bool(scale_out), True,
    )
    return out
