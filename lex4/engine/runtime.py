"""Lexicon v4 — Universal Zero-Sync CUDA-Graph-Capturable Blackwell MoE Runtime.

100% model-agnostic across GLM, DeepSeek-V3/R1, Qwen3-MoE, Llama-4, Mixtral, OLMoE:
  - Reads self-describing `.lex4` layer files directly into compact 5-tier GPU pools (supports TP=1/2/4/8
    intermediate sharding with zero re-quantization!).
  - T <= 4 (Single-token decode & MTP speculative decoding): 1-launch ALL-5-tiers unified CUDA
    Decode GEMV (`v4_unified_decode_gemv`) — zero sorting, zero CPU sync, 100% CUDA-Graph-Capturable!
  - T >= 5 (Batched decode & Prefill T=5..8192+): 1-launch ~6 us GPU counting-sort + dual FC1/FC2
    task builder (`v4_build_tier_tasks`) + Direct Blackwell SM121a PTX `mma.m16n8k32` zero-unpack
    FP8-LUT kernels — zero CPU sync, 100% CUDA-Graph-Capturable!
"""
from __future__ import annotations

import ctypes
import errno
import functools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    _RT_LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
    _RT_PREAD = _RT_LIBC.pread
    _RT_PREAD.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    _RT_PREAD.restype = ctypes.c_ssize_t
except OSError:
    _RT_PREAD = None

from .blackwell_mma import (
    get_blackwell_mma_ext,
    v4_mma_grouped_moe,
    v42_trellis_mma_grouped_moe,
    v44_trellis_v3_bf16_mma_grouped_moe,
    v44_trellis_v3_fp8_mma_grouped_moe,
)
from .codebooks import make_hadamard_128
from .format import V4LayerFile, align_up, codec_num_tiers, deserialize_matrix_payload, is_trellis_codec
from .kernels import (
    codebook_u8_to_packed,
    rht128_quant_fp8_per_row,
    swiglu_rht128_bf16,
    swiglu_rht128_quant_fp8_per_row,
)


@functools.lru_cache(maxsize=4)
def _shared_h128(device_str: str) -> torch.Tensor:
    return make_hadamard_128(torch.device(device_str), torch.bfloat16)


_ACTIVE_DECODE_QLEN: int = 1
_AUX_TAP_LAYERS: tuple[int, ...] = ()
_LAST_MOE_LAYER: int = -1


def set_active_decode_qlen(qlen: int) -> int:
    """Set uniform decode query length (anchor stride = d + 1) for the active step or CUDA graph."""
    global _ACTIVE_DECODE_QLEN
    prev = _ACTIVE_DECODE_QLEN
    _ACTIVE_DECODE_QLEN = int(qlen) if qlen and int(qlen) > 1 else 1
    return prev


def get_active_decode_qlen() -> int:
    """Return the active uniform decode query length (`1` for non-speculative / mixed / prefill)."""
    return _ACTIVE_DECODE_QLEN


def set_model_layer_topology(
    *,
    last_moe_layer: int | None = None,
    aux_tap_layers: tuple[int, ...] | None = None,
) -> None:
    """Record last MoE layer and speculative drafter aux tap layers for Free-Ride layer protection."""
    global _LAST_MOE_LAYER, _AUX_TAP_LAYERS
    if last_moe_layer is not None:
        _LAST_MOE_LAYER = int(last_moe_layer)
    if aux_tap_layers is not None:
        _AUX_TAP_LAYERS = tuple(sorted({int(i) for i in aux_tap_layers}))


class LexiconV4Workspace:
    """Shared per-device scratch workspace across all MoE layers (zero per-layer memory waste!).

    Pre-allocated for CUDA-Graph capture up to `init_max_tokens`; grows automatically in eager prefill.
    """

    def __init__(
        self,
        hidden_size: int,
        local_intermediate_size: int,
        num_experts: int,
        top_k: int,
        device: torch.device,
        gated: bool = True,
        init_max_tokens: int = 256,
    ):
        self.H = int(hidden_size)
        self.I = int(local_intermediate_size)
        self.fc1_n = (2 * self.I) if gated else self.I
        self.E = int(num_experts)
        self.top_k = int(top_k)
        self.device = device
        self.max_tokens = 0
        self.cap = 0
        self._retired_bufs: list[torch.Tensor] = []

        # Small static decode buffers (always fixed addresses for CUDA graphs, ~2.5 MiB shared across all layers!)
        dec_m = max(4 * self.top_k, 512)
        self.dec_fc1_f32 = torch.empty((4 * self.top_k, self.fc1_n), dtype=torch.float32, device=device)
        self.dec_fc1_bf16 = torch.empty((4 * self.top_k, self.fc1_n), dtype=torch.bfloat16, device=device)
        self.dec_xr_bf16 = torch.empty((64, self.H), dtype=torch.bfloat16, device=device)
        self.dec_mid_bf16 = torch.empty((dec_m, self.I), dtype=torch.bfloat16, device=device)
        self.dec_out_f32 = torch.empty((64, self.H), dtype=torch.float32, device=device)
        self.dec_u_tier_fc1 = torch.empty((512,), dtype=torch.int32, device=device)
        self.dec_u_loc_fc1 = torch.empty((512,), dtype=torch.int32, device=device)
        self.dec_u_tier_fc2 = torch.empty((512,), dtype=torch.int32, device=device)
        self.dec_u_loc_fc2 = torch.empty((512,), dtype=torch.int32, device=device)
        self.dec_u_m0 = torch.empty((512,), dtype=torch.int32, device=device)
        self.dec_u_mlen = torch.empty((512,), dtype=torch.int32, device=device)
        self.dec_n_tasks = torch.empty((1,), dtype=torch.int32, device=device)
        self.dummy_i32 = torch.empty((1,), dtype=torch.int32, device=device)
        self.n_hit_out = torch.empty((1,), dtype=torch.int32, device=device)
        self.empty_miss = torch.empty((0,), dtype=torch.uint8, device=device)
        # Fixed-address 64-byte alive_mask for zero-sync CUDA-graph lossless early-exit (enabled when
        # LEX4_EARLY_EXIT_TAU > 0; empty tensor otherwise so default v43 path has zero overhead).
        self.alive_mask_buf = torch.ones((64,), dtype=torch.uint8, device=device)
        _ee_tau = float(os.environ.get("LEX4_EARLY_EXIT_TAU", "0") or "0")
        _f1_on = (os.environ.get("LEX4_F1_ELASTIC", "0") or "0") == "1"
        self.alive_mask = self.alive_mask_buf if (_ee_tau > 0.0 or _f1_on) else self.empty_miss
        self.empty_f32 = torch.empty((0,), dtype=torch.float32, device=device)
        self.renorm_only_flags = torch.zeros((num_experts,), dtype=torch.uint8, device=device)

        self._x_rht_bf16: torch.Tensor | None = None
        self._mid_rht_bf16: torch.Tensor | None = None
        self._out_f32: torch.Tensor | None = None
        self.ensure_capacity(init_max_tokens)

    @property
    def x_rht_bf16(self) -> torch.Tensor:
        t = self._x_rht_bf16
        if t is None or int(t.shape[0]) < self.max_tokens:
            if t is not None:
                self._retired_bufs.append(t)
            t = torch.empty((self.max_tokens, self.H), dtype=torch.bfloat16, device=self.device)
            self._x_rht_bf16 = t
        return t

    @property
    def mid_rht_bf16(self) -> torch.Tensor:
        m_cap = self.max_tokens * self.top_k
        t = self._mid_rht_bf16
        if t is None or int(t.shape[0]) < m_cap:
            if t is not None:
                self._retired_bufs.append(t)
            t = torch.empty((m_cap, self.I), dtype=torch.bfloat16, device=self.device)
            self._mid_rht_bf16 = t
        return t

    @property
    def out_f32(self) -> torch.Tensor:
        t = self._out_f32
        if t is None or int(t.shape[0]) < self.max_tokens:
            if t is not None:
                self._retired_bufs.append(t)
            t = torch.empty((self.max_tokens, self.H), dtype=torch.float32, device=self.device)
            self._out_f32 = t
        return t

    def ensure_capacity(self, tokens: int) -> None:
        if tokens <= self.max_tokens:
            return
        # Retain any previously allocated workspace buffers so CUDA graphs captured before growth
        # can never dereference freed addresses (use-after-free / CUDA_ERROR_ILLEGAL_ADDRESS).
        if self.max_tokens > 0:
            for attr in (
                "sorted_tok_i32", "sorted_tok_i64", "sorted_w", "inv_pos",
                "fc1_te", "fc1_tm0", "fc1_tml", "fc1_ntasks",
                "fc2_te", "fc2_tm0", "fc2_tml", "fc2_ntasks",
                "_fc_buf", "x_fp8", "x_sc", "m_fp8", "m_sc",
                "_x_rht_bf16", "_mid_rht_bf16", "_out_f32",
            ):
                old = getattr(self, attr, None)
                if old is not None:
                    self._retired_bufs.append(old)
            self._x_rht_bf16 = None
            self._mid_rht_bf16 = None
            self._out_f32 = None
        T_cap = max(int(tokens), self.max_tokens * 2, 256)
        M_cap = T_cap * self.top_k
        # Worst-case task count per bucket: E + ceil(M_cap / 16)
        cap = self.E + (M_cap + 15) // 16 + 8
        dev = self.device
        self.max_tokens = T_cap
        self.cap = cap
        self.sorted_tok_i32 = torch.empty((M_cap,), dtype=torch.int32, device=dev)
        self.sorted_tok_i64 = torch.empty((M_cap,), dtype=torch.int64, device=dev)
        self.sorted_w = torch.empty((M_cap,), dtype=torch.float32, device=dev)
        self.inv_pos = torch.empty((M_cap,), dtype=torch.int32, device=dev)
        # 14 buckets covers both 5-tier (v1/v2) and 7-tier (v3) x {small, large}
        self.fc1_te = torch.empty((14, cap), dtype=torch.int32, device=dev)
        self.fc1_tm0 = torch.empty((14, cap), dtype=torch.int32, device=dev)
        self.fc1_tml = torch.empty((14, cap), dtype=torch.int32, device=dev)
        self.fc1_ntasks = torch.empty((14,), dtype=torch.int32, device=dev)
        self.fc2_te = torch.empty((14, cap), dtype=torch.int32, device=dev)
        self.fc2_tm0 = torch.empty((14, cap), dtype=torch.int32, device=dev)
        self.fc2_tml = torch.empty((14, cap), dtype=torch.int32, device=dev)
        self.fc2_ntasks = torch.empty((14,), dtype=torch.int32, device=dev)
        # Shared contiguous FC1/FC2 scratch (fc1_out is dead before fc2 launches -> halves MoE workspace!)
        fc_stride = max(self.fc1_n, self.H)
        self._fc_buf = torch.empty((M_cap * fc_stride,), dtype=torch.bfloat16, device=dev)
        self.fc1_out = self._fc_buf[:M_cap * self.fc1_n].view(M_cap, self.fc1_n)
        self.fc2_out = self._fc_buf[:M_cap * self.H].view(M_cap, self.H)
        self.x_fp8 = torch.empty((T_cap, self.H), dtype=torch.float8_e4m3fn, device=dev)
        self.x_sc = torch.empty((T_cap,), dtype=torch.float32, device=dev)
        self.m_fp8 = torch.empty((M_cap, self.I), dtype=torch.float8_e4m3fn, device=dev)
        self.m_sc = torch.empty((M_cap,), dtype=torch.float32, device=dev)


_BOOT_QD = 4
_BOOT_SLOTS = _BOOT_QD * 2  # Double-buffered 2 x QD=4 pinned staging (~96 MiB temp during boot, freed after load!)
_PIN_STAGING_CACHE: dict[str, dict[str, Any]] = {}


def release_pinned_staging() -> None:
    """Free reusable pinned host loader staging buffers & threadpool after all layers finish loading."""
    for entry in _PIN_STAGING_CACHE.values():
        pool = entry.get("pool")
        if pool is not None:
            pool.shutdown(wait=False)
    _PIN_STAGING_CACHE.clear()


def _get_pinned_staging(min_bytes: int, device: torch.device) -> dict[str, Any]:
    """Reusable double-buffered QD=4 pinned host staging (~96 MiB temp, freed post-boot).

    Pairs 4 parallel O_DIRECT `libc.pread` workers (~11-13 GB/s on PCIe Gen5 NVMe, zero page-cache
    bloat) with asynchronous `copy_stream` H2D transfers, cutting 83.5 GB boot load from ~84s -> ~8-12s!
    """
    key = str(device)
    entry = _PIN_STAGING_CACHE.get(key)
    need = align_up(max(min_bytes, 16 * 1024 * 1024), 4096)
    if entry is None or entry["bufs"][0].numel() < need:
        if entry is not None and entry.get("pool") is not None:
            entry["pool"].shutdown(wait=True)
        bufs = [torch.empty((need,), dtype=torch.uint8, pin_memory=True) for _ in range(_BOOT_SLOTS)]
        mvs = [memoryview(b.numpy()) for b in bufs]
        stream = torch.cuda.Stream(device=device)
        events = [torch.cuda.Event() for _ in range(_BOOT_SLOTS)]
        pool = ThreadPoolExecutor(max_workers=_BOOT_QD, thread_name_prefix="lexicon-v4-boot")
        entry = {
            "bufs": bufs,
            "mvs": mvs,
            "stream": stream,
            "evs": events,
            "pool": pool,
        }
        _PIN_STAGING_CACHE[key] = entry
    return entry


def _pread_boot_expert(
    fd_buf: int,
    fd_dir: int,
    eoff: int,
    elen: int,
    pin_buf: torch.Tensor,
    pin_mv: memoryview,
    has_fadv: bool,
    epadded: int = 0,
) -> None:
    """Thread-safe zero-copy O_DIRECT pread directly into 4096B-aligned pinned buffer (fallback safe)."""
    read_len = epadded if epadded >= elen else elen
    if (
        fd_dir >= 0
        and _RT_PREAD is not None
        and (eoff & 4095) == 0
        and (read_len & 4095) == 0
        and int(pin_buf.numel()) >= read_len
    ):
        ptr = int(pin_buf.data_ptr())
        if (ptr & 4095) == 0:
            got = 0
            while got < read_len:
                n = _RT_PREAD(fd_dir, ptr + got, read_len - got, eoff + got)
                if n < 0:
                    err = ctypes.get_errno()
                    if err == errno.EINTR:
                        continue
                    break
                if n == 0:
                    if got >= elen:
                        break
                    raise EOFError(f"Truncated O_DIRECT boot pread off={eoff}: {got}/{read_len}")
                got += int(n)
            if got >= elen:
                return
    got = 0
    while got < elen:
        chunk = os.pread(fd_buf, elen - got, eoff + got)
        if not chunk:
            raise EOFError(f"Truncated boot pread off={eoff}: {got}/{elen}")
        pin_mv[got:got + len(chunk)] = chunk
        got += len(chunk)
    if has_fadv:
        try:
            os.posix_fadvise(fd_buf, eoff, elen, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _alloc_tier_pool(
    cnt: int, K_in: int, N_out: int, tier: int, device: torch.device, dummy: torch.Tensor, codec: str = "symvq"
):
    """Allocate compact contiguous GPU tensors for `cnt` experts of tier `tier` (per-row FP16 scale)."""
    if cnt == 0:
        return dummy, dummy, dummy, dummy.to(torch.float16)
    w_sc = torch.empty((cnt, N_out), dtype=torch.float16, device=device)
    if is_trellis_codec(codec):
        K128 = K_in // 128
        W64 = 4 + int(tier)
        p0 = torch.empty((cnt, K128, W64, N_out), dtype=torch.int64, device=device)
        return p0, dummy, dummy, w_sc
    K64 = K_in // 64
    if tier == 0:
        p0 = torch.empty((cnt, K64, N_out, 8), dtype=torch.uint16, device=device)
        return p0, dummy, dummy, w_sc
    if tier == 1:
        p0 = torch.empty((cnt, K64, N_out, 16), dtype=torch.uint8, device=device)
        p1 = torch.empty((cnt, K64, N_out), dtype=torch.int32, device=device)
        return p0, p1, dummy, w_sc
    if tier == 2:
        p0 = torch.empty((cnt, K64, N_out, 16), dtype=torch.uint8, device=device)
        p1 = torch.empty((cnt, K64, N_out), dtype=torch.int64, device=device)
        return p0, p1, dummy, w_sc
    if tier == 3:
        p0 = torch.empty((cnt, K64, N_out, 16), dtype=torch.uint8, device=device)
        p1 = torch.empty((cnt, K64, N_out), dtype=torch.int64, device=device)
        p2 = torch.empty((cnt, K64, N_out), dtype=torch.int32, device=device)
        return p0, p1, p2, w_sc
    if tier == 4:
        p0 = torch.empty((cnt, K64, N_out, 32), dtype=torch.uint8, device=device)
        return p0, dummy, dummy, w_sc
    raise ValueError(f"Unknown tier {tier}")


def _slice_fc1_tp(arr: np.ndarray, I_full: int, i0: int, i1: int, gated: bool, codec: str = "symvq") -> np.ndarray:
    """Slice FC1 plane or scale along intermediate axis for TP sharding."""
    if is_trellis_codec(codec) and arr.ndim == 3:
        # [K128, W64, 2*I] -> slice axis 2
        if not gated:
            return np.ascontiguousarray(arr[:, :, i0:i1])
        return np.ascontiguousarray(np.concatenate([arr[:, :, i0:i1], arr[:, :, I_full + i0:I_full + i1]], axis=2))
    if not gated:
        return np.ascontiguousarray(arr[i0:i1] if arr.ndim == 1 else arr[:, i0:i1])
    if arr.ndim == 1:
        return np.ascontiguousarray(np.concatenate([arr[i0:i1], arr[I_full + i0:I_full + i1]], axis=0))
    return np.ascontiguousarray(np.concatenate([arr[:, i0:i1], arr[:, I_full + i0:I_full + i1]], axis=1))


def _slice_fc2_tp(arr: np.ndarray, i0: int, i1: int, codec: str = "symvq") -> np.ndarray:
    """Slice FC2 plane along K=I axis for TP sharding (scales [H] stay intact!)."""
    if arr.ndim == 1:
        return np.ascontiguousarray(arr)
    if is_trellis_codec(codec):
        return np.ascontiguousarray(arr[i0 // 128:i1 // 128])
    return np.ascontiguousarray(arr[i0 // 64:i1 // 64])


def _pin_view_matrix_planes(
    pin_u8: torch.Tensor,
    offset: int,
    N: int,
    K: int,
    tier: int,
    codec: str = "symvq",
):
    """Zero-copy pinned PyTorch tensor views directly inside `pin_u8` -> `(p0, p1, p2, w_sc, next_off)`."""
    cur = offset

    def _take(shape, dtype: torch.dtype):
        nonlocal cur
        nbytes = int(np.prod(shape)) * dtype.itemsize
        t = pin_u8[cur:cur + nbytes].view(dtype).view(shape)
        cur += align_up(nbytes, 16)
        return t

    if is_trellis_codec(codec):
        K128 = K // 128
        W64 = 4 + int(tier)
        p0 = _take((K128, W64, N), torch.int64)
        p1 = p2 = None
    else:
        K64 = K // 64
        if tier == 0:
            p0 = _take((K64, N, 8), torch.uint16)
            p1 = p2 = None
        elif tier == 1:
            p0 = _take((K64, N, 16), torch.uint8)
            p1 = _take((K64, N), torch.int32)
            p2 = None
        elif tier == 2:
            p0 = _take((K64, N, 16), torch.uint8)
            p1 = _take((K64, N), torch.int64)
            p2 = None
        elif tier == 3:
            p0 = _take((K64, N, 16), torch.uint8)
            p1 = _take((K64, N), torch.int64)
            p2 = _take((K64, N), torch.int32)
        elif tier == 4:
            p0 = _take((K64, N, 32), torch.uint8)
            p1 = p2 = None
        else:
            raise ValueError(f"Unknown tier {tier}")
    w_sc = _take((N,), torch.float16)
    return p0, p1, p2, w_sc, cur


class LexiconV4MoELayer:
    """Universal GPU-resident 5-tier mixed-rate MoE layer backed by `.lex4` (v1 SymVQ & v2 Trellis-L14)."""

    def __init__(
        self,
        *,
        layer_index: int,
        hidden_size: int,
        local_intermediate_size: int,
        num_experts: int,
        top_k: int,
        gated: bool,
        swiglu_limit: float,
        s_in: torch.Tensor,
        s_mid: torch.Tensor,
        cb_mma: list[torch.Tensor],
        cb_scales: list[float],
        e_to_tier_fc1: torch.Tensor,
        e_to_loc_fc1: torch.Tensor,
        e_to_tier_fc2: torch.Tensor,
        e_to_loc_fc2: torch.Tensor,
        counts_fc1: list[int],
        counts_fc2: list[int],
        fc1_p0: list[torch.Tensor],
        fc1_p1: list[torch.Tensor],
        fc1_p2: list[torch.Tensor],
        fc1_sc: list[torch.Tensor],
        fc2_p0: list[torch.Tensor],
        fc2_p1: list[torch.Tensor],
        fc2_p2: list[torch.Tensor],
        fc2_sc: list[torch.Tensor],
        device: torch.device,
        codec: str = "symvq",
        g_lut_u8: torch.Tensor | None = None,
        g_lut_bf16_u16: torch.Tensor | None = None,
        g_lut_f32: torch.Tensor | None = None,
        g_scale: float = 1.0,
        pager=None,
        model_dir: str | Path | None = None,
    ):
        self.layer_index = layer_index
        self.H = hidden_size
        self.I = local_intermediate_size
        self.fc1_n = (2 * self.I) if gated else self.I
        self.E = num_experts
        self.top_k = top_k
        self.gated = gated
        self.swiglu_limit = float(swiglu_limit) if swiglu_limit is not None else 0.0
        self.device = device
        self.codec = str(codec)
        self.n_tiers = codec_num_tiers(self.codec)
        self.g_lut_u8 = g_lut_u8
        self.g_lut_bf16_u16 = g_lut_bf16_u16
        self.g_lut_f32 = g_lut_f32
        self.g_scale = float(g_scale)
        self.H128 = _shared_h128(str(device))
        self.s_in = s_in
        self.s_mid = s_mid
        self.cb_mma = cb_mma
        self.cb_scales = cb_scales
        self.e_to_tier_fc1 = e_to_tier_fc1
        self.e_to_loc_fc1 = e_to_loc_fc1
        self.e_to_tier_fc2 = e_to_tier_fc2
        self.e_to_loc_fc2 = e_to_loc_fc2
        self.counts_fc1 = counts_fc1
        self.counts_fc2 = counts_fc2
        self.fc1_p0 = fc1_p0
        self.fc1_p1 = fc1_p1
        self.fc1_p2 = fc1_p2
        self.fc1_sc = fc1_sc
        self.fc2_p0 = fc2_p0
        self.fc2_p1 = fc2_p1
        self.fc2_p2 = fc2_p2
        self.fc2_sc = fc2_sc
        self.pager = pager
        self._router_rerouted = False
        if self.pager is not None:
            self.pager.attach_layer(self)
        default_chunk = "2048" if (self.pager is None and self.codec == "trellis_l14_v3") else "512"
        self.max_prefill_chunk = int(
            os.environ.get("LEX4_PREFILL_CHUNK")
            or os.environ.get("LEXICON_V4_PREFILL_CHUNK")
            or default_chunk
        )
        self.v3_prefill_fp8 = (os.environ.get("LEX4_V3_PREFILL_FP8", "0") == "1")
        self.v3_prefill_v45 = (os.environ.get("LEX4_V3_PREFILL_V45", "1") != "0")
        self.v3_prefill_red_bf16 = (os.environ.get("LEX4_V3_PREFILL_RED_BF16", "1") != "0")
        self.v3_v45_min_t = int(os.environ.get("LEX4_V3_V45_MIN_T", "128"))
        # Benchmarked on GB10: v45 BM=128 (2 CTAs/SM + empty-warp skip) beats 512-thread BM=256 (1 CTA/SM) by 5%; opt-in only.
        self.v51_prefill_bm256 = (os.environ.get("LEX4_V51_PREFILL_BM256", "0") == "1")
        self._n_resident_eff = int(sum(counts_fc1)) if pager is not None else int(self.E)
        # Opt-in Free-Ride Coalesced Top-K for uniform speculative decode graphs (0 = disabled).
        self.freeride_keep_k = int(os.environ.get("LEX4_FREE_RIDE_KEEP_K", "0") or "0")
        self.freeride_max_tail_w = float(os.environ.get("LEX4_FREE_RIDE_MAX_TAIL_W", "1.0") or "1.0")
        self.freeride_renorm = (os.environ.get("LEX4_FREE_RIDE_RENORM", "0") == "1")
        _raw_prot = os.environ.get("LEX4_FREE_RIDE_PROTECT_LAYERS", "auto").strip().lower()
        if _raw_prot in ("", "none", "off"):
            self._freeride_protect_explicit: set[int] | None = set()
        elif _raw_prot == "auto":
            self._freeride_protect_explicit = None
        else:
            self._freeride_protect_explicit = {int(tok) for tok in _raw_prot.split(",") if tok.strip()}
        # Physics-derived split-K lookup table for Trellis v3 decode T=0..64 (using resident expert count!).
        from ..physics import detect_gpu_spec, plan_decode_split_k

        _dev_idx = int(device.index or 0) if device.type == "cuda" else 0
        _gpu_spec = detect_gpu_spec(_dev_idx)
        self._v3_sk_lut: tuple[tuple[int, int], ...] = tuple(
            plan_decode_split_k(
                _gpu_spec,
                num_tokens=t,
                num_experts=max(1, self._n_resident_eff),
                top_k=self.top_k,
                hidden_size=self.H,
                intermediate_size=self.I,
            )
            for t in range(65)
        )
        # Pre-warm CUDA extension once on layer creation (safe outside CUDA graphs!)
        self.ext = get_blackwell_mma_ext()
        self.model_dir = Path(model_dir) if model_dir is not None else None
        # Opt-in SM120/SM121 dual-resident NVFP4 W4A4 prefill shadow ("Mullet Quantization")
        self.nvfp4_prefill_min_t = int(os.environ.get("LEX4_NVFP4_PREFILL_MIN_T", "1024") or "1024")
        from .nvfp4_prefill import maybe_build_nvfp4_shadow

        self.nvfp4_shadow = maybe_build_nvfp4_shadow(self)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        tp_size: int = 1,
        tp_rank: int = 0,
        keep_fraction: float = 1.0,
        model_dir: str | Path | None = None,
    ) -> "LexiconV4MoELayer":
        """Load a `.lex4` layer file directly into compact 5-tier GPU pools via zero-swap pinned streaming."""
        lf = V4LayerFile(str(path), direct=False)
        try:
            hdr = lf.header
            codec = lf.codec
            H = int(hdr.hidden_size)
            I_full = int(hdr.intermediate_size)
            E = int(hdr.num_experts)
            top_k = int(hdr.top_k)
            gated = bool(hdr.gated)
            assert hdr.group_size <= 0 and hdr.scale_dtype == "float16", (
                f"LexiconV4MoELayer expects per-row FP16 scales, got g={hdr.group_size}, dt={hdr.scale_dtype}"
            )
            assert I_full % tp_size == 0
            I_loc = I_full // tp_size
            assert I_loc % 128 == 0, f"Local intermediate_size {I_loc} must be divisible by 128"
            i0, i1 = tp_rank * I_loc, (tp_rank + 1) * I_loc
            fc1_n_full = (2 * I_full) if gated else I_full
            fc1_n_loc = (2 * I_loc) if gated else I_loc

            s_in_np, s_mid_np = lf.read_signs()
            s_in = torch.from_numpy(s_in_np.astype(np.float32)).to(device=device, dtype=torch.bfloat16).contiguous()
            s_mid = torch.from_numpy(s_mid_np[i0:i1].astype(np.float32)).to(device=device, dtype=torch.bfloat16).contiguous()

            cb_mma: list[torch.Tensor] = []
            cb_scales: list[float] = []
            g_lut_u8 = None
            g_lut_bf16_u16 = None
            g_lut_f32 = None
            g_scale = 1.0
            n_tiers = codec_num_tiers(codec)
            if codec == "trellis_l14_v3":
                g_u16_np, _ = lf.read_codebook(0)
                g_lut_bf16_u16 = torch.from_numpy(g_u16_np).to(device=device, dtype=torch.uint16).contiguous()
                g_lut_f32 = g_lut_bf16_u16.view(torch.bfloat16).to(torch.float32).contiguous()
                g_max = float(g_lut_f32.abs().max().item())
                g_scale = max(g_max / 448.0, 1e-12)
                g_lut_u8 = (g_lut_f32 / g_scale).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
                cb_scales = [1.0] * n_tiers
            elif codec == "trellis_l14":
                g_u8_np, g_sc = lf.read_codebook(0)
                g_scale = float(g_sc)
                g_lut_u8 = torch.from_numpy(g_u8_np).to(device=device, dtype=torch.uint8).contiguous()
                g_lut_f32 = (g_lut_u8.view(torch.float8_e4m3fn).to(torch.float32) * g_scale).contiguous()
                cb_scales = [g_scale] * n_tiers
            else:
                for tid in range(n_tiers):
                    cb_u8_np, cb_sc = lf.read_codebook(tid)
                    cb_u8 = torch.from_numpy(cb_u8_np).to(device=device, dtype=torch.uint8)
                    if tid == 0:
                        cb_p = cb_u8.contiguous().view(torch.int32).reshape(-1).contiguous()
                    else:
                        cb_p = codebook_u8_to_packed(cb_u8)
                    cb_mma.append(cb_p)
                    cb_scales.append(float(cb_sc))

            # Assign local pool IDs per tier (independent for FC1 & FC2 -> full matrix-split support!)
            et1 = [int(em["tier_fc1"]) for em in hdr.experts]
            et2 = [int(em["tier_fc2"]) for em in hdr.experts]
            layer_pager = None
            if keep_fraction < 0.999:
                from .pager import (
                    V4LayerPager,
                    V4TierSlotAllocator,
                    compute_layer_cache_plan,
                    load_expert_priority_and_scores,
                    load_rtaq_pin_experts,
                )

                elens = [int(em["length"]) for em in hdr.experts]
                prio, prio_scores = load_expert_priority_and_scores(
                    model_dir or Path(path).parent, int(hdr.layer_index), E, et1, et2
                )
                rtaq_pins = load_rtaq_pin_experts(model_dir or Path(path).parent, int(hdr.layer_index), E)
                pinned, n_cache_fc1, n_cache_fc2, preload = compute_layer_cache_plan(
                    et1, et2, elens, prio, keep_fraction=keep_fraction, force_pin_experts=rtaq_pins, n_tiers=n_tiers
                )
                half_life = float(os.environ.get("LEXICON_V4_SCORE_HALF_LIFE", "512"))
                allocator = V4TierSlotAllocator(
                    et1, et2, pinned, n_cache_fc1, n_cache_fc2,
                    half_life=half_life, init_scores=prio_scores,
                )
                allocator.n_rtaq_forced = len(rtaq_pins)
                for pe in preload:
                    allocator.allocate_for(pe)
                counts_fc1 = list(allocator.total_slots_fc1)
                counts_fc2 = list(allocator.total_slots_fc2)
                el1 = list(allocator.loc1)
                el2 = list(allocator.loc2)
                layer_pager = V4LayerPager(
                    layer_index=int(hdr.layer_index),
                    file_path=path,
                    codec=codec,
                    H=H,
                    I_full=I_full,
                    I_loc=I_loc,
                    gated=gated,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    experts_meta=hdr.experts,
                    allocator=allocator,
                    device=device,
                )
            else:
                counts_fc1 = [0] * n_tiers
                counts_fc2 = [0] * n_tiers
                el1, el2 = [], []
                for t1, t2 in zip(et1, et2):
                    el1.append(counts_fc1[t1]); counts_fc1[t1] += 1
                    el2.append(counts_fc2[t2]); counts_fc2[t2] += 1

            dummy = torch.zeros((1,), dtype=torch.int32, device=device)
            fc1_p0, fc1_p1, fc1_p2, fc1_sc = [], [], [], []
            fc2_p0, fc2_p1, fc2_p2, fc2_sc = [], [], [], []
            for tid in range(n_tiers):
                a0, a1, a2, asc = _alloc_tier_pool(counts_fc1[tid], H, fc1_n_loc, tid, device, dummy, codec=codec)
                b0, b1, b2, bsc = _alloc_tier_pool(counts_fc2[tid], I_loc, H, tid, device, dummy, codec=codec)
                fc1_p0.append(a0); fc1_p1.append(a1); fc1_p2.append(a2); fc1_sc.append(asc)
                fc2_p0.append(b0); fc2_p1.append(b1); fc2_p2.append(b2); fc2_sc.append(bsc)

            # Zero-swap double-buffered QD=4 O_DIRECT pinned streaming directly from NVMe into GPU pools!
            # Peak temp host RAM is ~96 MiB (freed after boot via release_pinned_staging()), saturating
            # PCIe Gen5 NVMe (~11-13 GB/s) with ZERO Linux page-cache bloat or swap pressure!
            max_exp_len = max(
                (int(em.get("padded", (int(em["length"]) + 4095) & ~4095)) for em in hdr.experts),
                default=0,
            )
            stage = _get_pinned_staging(max_exp_len, device)
            pin_bufs = stage["bufs"]
            pin_mvs = stage["mvs"]
            copy_stream = stage["stream"]
            evs = stage["evs"]
            pool = stage["pool"]
            has_fadv = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")

            to_load = [
                (
                    e,
                    int(em["offset"]),
                    int(em["length"]),
                    int(em.get("padded", (int(em["length"]) + 4095) & ~4095)),
                    et1[e],
                    el1[e],
                    et2[e],
                    el2[e],
                )
                for e, em in enumerate(hdr.experts)
                if el1[e] >= 0
            ]
            to_load.sort(key=lambda item: item[1])

            fd_buf = os.open(str(path), os.O_RDONLY)
            fd_dir = -1
            if (
                _RT_PREAD is not None
                and hasattr(os, "O_DIRECT")
                and (os.environ.get("LEX4_ODIRECT") or os.environ.get("LEXICON_V4_ODIRECT") or "1") != "0"
            ):
                try:
                    fd_dir = os.open(str(path), os.O_RDONLY | os.O_DIRECT)
                except OSError:
                    fd_dir = -1

            try:
                slot_busy = [False] * _BOOT_SLOTS
                half = 0
                for off_i in range(0, len(to_load), _BOOT_QD):
                    batch = to_load[off_i:off_i + _BOOT_QD]
                    base = half * _BOOT_QD
                    half ^= 1
                    slots = [base + j for j in range(len(batch))]
                    for bi in slots:
                        if slot_busy[bi]:
                            evs[bi].synchronize()
                            slot_busy[bi] = False

                    if len(batch) == 1:
                        _, eoff, elen, epad, *_ = batch[0]
                        _pread_boot_expert(fd_buf, fd_dir, eoff, elen, pin_bufs[slots[0]], pin_mvs[slots[0]], has_fadv, epadded=epad)
                    else:
                        futs = [
                            pool.submit(
                                _pread_boot_expert,
                                fd_buf, fd_dir, item[1], item[2], pin_bufs[bi], pin_mvs[bi], has_fadv, item[3],
                            )
                            for item, bi in zip(batch, slots)
                        ]
                        for f in futs:
                            f.result()

                    for (e, eoff, elen, epad, t1, l1, t2, l2), bi in zip(batch, slots):
                        if tp_size == 1:
                            p0_1, p1_1, p2_1, sc_1, nxt = _pin_view_matrix_planes(
                                pin_bufs[bi], 0, fc1_n_full, H, t1, codec=codec
                            )
                            p0_2, p1_2, p2_2, sc_2, _ = _pin_view_matrix_planes(
                                pin_bufs[bi], nxt, H, I_full, t2, codec=codec
                            )
                            with torch.cuda.stream(copy_stream):
                                fc1_p0[t1][l1].copy_(p0_1, non_blocking=True)
                                if p1_1 is not None:
                                    fc1_p1[t1][l1].copy_(p1_1, non_blocking=True)
                                if p2_1 is not None:
                                    fc1_p2[t1][l1].copy_(p2_1, non_blocking=True)
                                fc1_sc[t1][l1].copy_(sc_1, non_blocking=True)

                                fc2_p0[t2][l2].copy_(p0_2, non_blocking=True)
                                if p1_2 is not None:
                                    fc2_p1[t2][l2].copy_(p1_2, non_blocking=True)
                                if p2_2 is not None:
                                    fc2_p2[t2][l2].copy_(p2_2, non_blocking=True)
                                fc2_sc[t2][l2].copy_(sc_2, non_blocking=True)
                                evs[bi].record(copy_stream)
                                slot_busy[bi] = True
                        else:
                            view = pin_mvs[bi][:elen]
                            p0, p1, p2, sc, nxt = deserialize_matrix_payload(
                                view, 0, fc1_n_full, H, t1, group_size=0, scale_bytes=2, codec=codec
                            )
                            p0 = _slice_fc1_tp(p0, I_full, i0, i1, gated, codec=codec)
                            if p1 is not None:
                                p1 = _slice_fc1_tp(p1, I_full, i0, i1, gated, codec=codec)
                            if p2 is not None:
                                p2 = _slice_fc1_tp(p2, I_full, i0, i1, gated, codec=codec)
                            sc = _slice_fc1_tp(sc, I_full, i0, i1, gated, codec=codec)
                            fc1_p0[t1][l1].copy_(torch.from_numpy(p0))
                            if p1 is not None:
                                fc1_p1[t1][l1].copy_(torch.from_numpy(p1))
                            if p2 is not None:
                                fc1_p2[t1][l1].copy_(torch.from_numpy(p2))
                            fc1_sc[t1][l1].copy_(torch.from_numpy(sc))

                            p0, p1, p2, sc, _ = deserialize_matrix_payload(
                                view, nxt, H, I_full, t2, group_size=0, scale_bytes=2, codec=codec
                            )
                            p0 = _slice_fc2_tp(p0, i0, i1, codec=codec)
                            if p1 is not None:
                                p1 = _slice_fc2_tp(p1, i0, i1, codec=codec)
                            if p2 is not None:
                                p2 = _slice_fc2_tp(p2, i0, i1, codec=codec)
                            fc2_p0[t2][l2].copy_(torch.from_numpy(p0))
                            if p1 is not None:
                                fc2_p1[t2][l2].copy_(torch.from_numpy(p1))
                            if p2 is not None:
                                fc2_p2[t2][l2].copy_(torch.from_numpy(p2))
                            fc2_sc[t2][l2].copy_(torch.from_numpy(sc))

                if fd_dir < 0 and has_fadv:
                    try:
                        os.posix_fadvise(fd_buf, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            finally:
                if fd_dir >= 0:
                    try:
                        os.close(fd_dir)
                    except OSError:
                        pass
                try:
                    os.close(fd_buf)
                except OSError:
                    pass

            copy_stream.synchronize()

            return cls(
                layer_index=int(hdr.layer_index),
                hidden_size=H,
                local_intermediate_size=I_loc,
                num_experts=E,
                top_k=top_k,
                gated=gated,
                swiglu_limit=hdr.swiglu_limit if hdr.swiglu_limit is not None else 0.0,
                s_in=s_in,
                s_mid=s_mid,
                cb_mma=cb_mma,
                cb_scales=cb_scales,
                e_to_tier_fc1=torch.tensor(et1, dtype=torch.int32, device=device),
                e_to_loc_fc1=torch.tensor(el1, dtype=torch.int32, device=device),
                e_to_tier_fc2=torch.tensor(et2, dtype=torch.int32, device=device),
                e_to_loc_fc2=torch.tensor(el2, dtype=torch.int32, device=device),
                counts_fc1=counts_fc1,
                counts_fc2=counts_fc2,
                fc1_p0=fc1_p0, fc1_p1=fc1_p1, fc1_p2=fc1_p2, fc1_sc=fc1_sc,
                fc2_p0=fc2_p0, fc2_p1=fc2_p1, fc2_p2=fc2_p2, fc2_sc=fc2_sc,
                device=device,
                codec=codec,
                g_lut_u8=g_lut_u8,
                g_lut_bf16_u16=g_lut_bf16_u16,
                g_lut_f32=g_lut_f32,
                g_scale=g_scale,
                pager=layer_pager,
                model_dir=model_dir,
            )
        finally:
            lf.close()

    def _is_freeride_protected(self) -> bool:
        """Return True if this layer must keep 100% exact top-k even during speculative decode."""
        if self._freeride_protect_explicit is not None:
            return self.layer_index in self._freeride_protect_explicit
        if self.layer_index <= 1:
            return True
        if _LAST_MOE_LAYER >= 0 and self.layer_index >= _LAST_MOE_LAYER:
            return True
        for tap in _AUX_TAP_LAYERS:
            if self.layer_index == tap - 1:
                return True
        return False

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        ws: LexiconV4Workspace,
    ) -> torch.Tensor:
        """Zero-sync, 100%-CUDA-Graph-Capturable forward pass across ALL batch sizes T=1..8192+."""
        T, H = hidden_states.shape
        if T == 0:
            return output
        capturing = torch.cuda.is_current_stream_capturing()
        exact_step = self.pager is not None and not capturing and self.pager.is_exact_step(T)
        # Eager adaptive heavy-mass prefill warming (runs ONCE per vLLM prefill call BEFORE 512-tok chunking!)
        # If the vLLM router wrapper already ran prepare_prefill_adaptive + resident rerouting, skip here!
        is_adaptive_prefill = (
            self.pager is not None
            and not self._router_rerouted
            and T > 16
            and not exact_step
            and not capturing
        )
        if is_adaptive_prefill:
            if self.pager.step_mode() == "fast":
                self.pager.prepare_prefill_adaptive(
                    topk_ids, topk_weights, sync_cap_override=0, async_cap_override=0
                )
            else:
                self.pager.prepare_prefill_adaptive(topk_ids, topk_weights)
        # Bound peak prefill workspace to <= 512 tokens (~45 MiB instead of ~625 MiB at T=4096!)
        # T <= 16 CUDA-graph decode captures bypass this check.
        max_chunk = self.max_prefill_chunk
        if T > max_chunk > 0:
            for off in range(0, T, max_chunk):
                end = min(T, off + max_chunk)
                if is_adaptive_prefill or self.pager is None or (self._router_rerouted and not exact_step):
                    self._forward_chunk(
                        hidden_states[off:end],
                        topk_ids[off:end],
                        topk_weights[off:end],
                        output[off:end],
                        ws,
                        renorm_no_signal=is_adaptive_prefill,
                    )
                else:
                    self.forward(
                        hidden_states[off:end],
                        topk_ids[off:end],
                        topk_weights[off:end],
                        output[off:end],
                        ws,
                    )
            return output
        # Exact 100% zero-thrash wave mode (live `exact` mode or LEXICON_V4_PREFILL_SYNC_MAX < 0).
        # Covers both T > 16 prefill AND rare T <= 16 decode bursts exceeding single-wave tier cache!
        decode_ready = T <= 16 and exact_step and self.pager.consume_exact_decode_ready()
        if exact_step and not decode_ready:
            plan = self.pager.plan_prefill_waves(
                topk_ids, topk_weights=topk_weights if T > 16 else None
            )
            if plan is not None:
                res_wave, cold_waves = plan
                ws.ensure_capacity(T)
                out_f32 = ws.out_f32[:T]
                out_f32.zero_()
                ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
                neg1 = torch.full_like(ids_i32, -1)
                if res_wave:
                    mask_lut = torch.zeros((self.E,), dtype=torch.bool, device=self.device)
                    mask_lut[torch.tensor(res_wave, dtype=torch.long, device=self.device)] = True
                    w_ids = torch.where(mask_lut[ids_i32.clamp(0, self.E - 1)], ids_i32, neg1)
                    self._forward_chunk(hidden_states, w_ids, topk_weights, output, ws, wave_accum_f32=out_f32)
                cnt_as = "exact_decode" if T <= 16 else "prefill"
                for cw in cold_waves:
                    self.pager.load_wave_sync(cw, count_as=cnt_as)
                    mask_lut = torch.zeros((self.E,), dtype=torch.bool, device=self.device)
                    mask_lut[torch.tensor(cw, dtype=torch.long, device=self.device)] = True
                    w_ids = torch.where(mask_lut[ids_i32.clamp(0, self.E - 1)], ids_i32, neg1)
                    self._forward_chunk(hidden_states, w_ids, topk_weights, output, ws, wave_accum_f32=out_f32)
                self.pager.exact_wave_passes = getattr(self.pager, "exact_wave_passes", 0) + len(cold_waves)
                output.copy_(out_f32)
                return output
        return self._forward_chunk(
            hidden_states, topk_ids, topk_weights, output, ws, renorm_no_signal=is_adaptive_prefill
        )

    def _forward_chunk(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        ws: LexiconV4Workspace,
        *,
        wave_accum_f32: torch.Tensor | None = None,
        renorm_no_signal: bool = False,
    ) -> torch.Tensor:
        T, H = hidden_states.shape
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        K_top = topk_ids.shape[1]
        M_tot = T * K_top
        ids_flat = topk_ids.reshape(-1)
        if ids_flat.dtype != torch.int32 or not ids_flat.is_contiguous():
            ids_flat = ids_flat.to(torch.int32).contiguous()
        w_flat = topk_weights.reshape(-1)
        if w_flat.dtype != torch.float32 or not w_flat.is_contiguous():
            w_flat = w_flat.to(torch.float32).contiguous()

        is_trellis_v2 = (self.codec == "trellis_l14")
        is_trellis_v3 = (self.codec == "trellis_l14_v3")
        is_trellis = is_trellis_v2 or is_trellis_v3
        # In wave_accum_f32 / exact mode, disable miss renorm & miss flag writes (all experts are resident!).
        # In adaptive prefill mode (renorm_no_signal=True), keep exact w_all/w_hit renorm via ws.renorm_only_flags
        # without flooding pager.miss_flags with 1-token dust!
        exact_no_miss = (
            self.pager is not None
            and self.pager.is_exact_step(T)
            and not torch.cuda.is_current_stream_capturing()
        )
        if (
            self.pager is None
            or wave_accum_f32 is not None
            or exact_no_miss
            or (self._router_rerouted and self.pager.prefill_sync_max >= 0)
        ):
            miss_arg = ws.empty_miss
        elif renorm_no_signal:
            miss_arg = ws.renorm_only_flags
        else:
            miss_arg = self.pager.miss_flags

        # Path A-Trellis (v4.3.4 / v4.4): T <= 64 (M_tot <= 512, matching MAX_T=64 in v43_pack_decode_groups)
        # Zero-Spill Unique-Expert Batched Trellis Decode (95-97.5% DRAM roof, covers C4/C8 up to d=7!)
        if (
            is_trellis
            and self.gated
            and T <= 64
            and M_tot <= 512
            and self.E <= 2048
            and (H % 128 == 0)
            and (self.I % 128 == 0)
            and ws._fc_buf.numel() >= 2 * M_tot * self.fc1_n
        ):
            st_i32 = ws.sorted_tok_i32[:M_tot]
            sw = ws.sorted_w[:M_tot]
            qlen = _ACTIVE_DECODE_QLEN
            eff_keep_k = 0 if self._is_freeride_protected() else self.freeride_keep_k
            has_alive_mask = ws.alive_mask.numel() > 0
            use_freeride = (
                not exact_no_miss
                and wave_accum_f32 is None
                and K_top <= 16
                and hasattr(self.ext, "v46_pack_decode_groups_freeride")
                and (
                    (has_alive_mask and eff_keep_k == 0)
                    or (eff_keep_k > 0 and qlen >= 2 and T >= qlen and (T % qlen == 0))
                )
            )
            if use_freeride:
                self.ext.v46_pack_decode_groups_freeride(
                    ids_flat, w_flat,
                    self.e_to_tier_fc1, self.e_to_loc_fc1,
                    self.e_to_tier_fc2, self.e_to_loc_fc2,
                    miss_arg, ws.n_hit_out,
                    st_i32, sw,
                    ws.dec_u_tier_fc1, ws.dec_u_loc_fc1,
                    ws.dec_u_tier_fc2, ws.dec_u_loc_fc2,
                    ws.dec_u_m0, ws.dec_u_mlen, ws.dec_n_tasks,
                    ws.alive_mask,
                    self.E, K_top, qlen,
                    eff_keep_k, self.freeride_max_tail_w, self.freeride_renorm,
                )
            else:
                self.ext.v43_pack_decode_groups(
                    ids_flat, w_flat,
                    self.e_to_tier_fc1, self.e_to_loc_fc1,
                    self.e_to_tier_fc2, self.e_to_loc_fc2,
                    miss_arg, ws.n_hit_out,
                    st_i32, sw,
                    ws.dec_u_tier_fc1, ws.dec_u_loc_fc1,
                    ws.dec_u_tier_fc2, ws.dec_u_loc_fc2,
                    ws.dec_u_m0, ws.dec_u_mlen, ws.dec_n_tasks,
                    self.E, K_top,
                )
            xr = ws.dec_xr_bf16[:T]
            out_f32 = ws.dec_out_f32[:T]
            # Fused warp-register FWHT-128 + 48-SM parallel out_f32 zeroing (~3.4 us!)
            self.ext.v43_rht128_bf16_zero(hidden_states, self.s_in, xr, out_f32)
            if is_trellis_v3:
                # Physics-derived SM-saturation split-K (GB10: T<=12 -> sk1=2, T<=4 -> sk2=2;
                # automatically widens split-K on higher-SM GPUs like RTX 5090 / H100 / B200).
                sk1, sk2 = self._v3_sk_lut[T]
            else:
                # T=2..4: sk1=1 hits 98.0% DRAM roof with zero split-K write doubling & higher precision;
                # T=1 (8 experts) and T=5..16: sk1=2 hits 99.4% DRAM roof (232.6 GB/s on GB10)!
                sk1 = 1 if (2 <= T <= 4) else (2 if (H >> 7) >= 2 else 1)
                sk2 = 2 if (self.I >> 7) >= 2 else 1
            # An expert with c > 8 tokens splits into ceil(c/8) tasks -> upper bound is min(M_tot, E_res + M_tot // 8)
            u_max = min(M_tot, self._n_resident_eff + (M_tot // 8))
            # Zero-copy reuse of ws._fc_buf for zero-atomic split-K2 FC1 partials [2, M_tot, fc1_n]
            fc1_parts = ws._fc_buf[:2 * M_tot * self.fc1_n].view(2, M_tot, self.fc1_n)
            dec_gemm = (
                self.ext.v44_trellis_v3_unique_decode_gemm
                if is_trellis_v3
                else self.ext.v43_trellis_unique_decode_gemm
            )
            dec_gemm(
                xr, self.fc1_p0, self.fc1_sc, self.g_lut_f32,
                ws.dec_u_tier_fc1, ws.dec_u_loc_fc1, ws.dec_u_m0, ws.dec_u_mlen,
                ws.dec_n_tasks, st_i32, sw, fc1_parts if sk1 == 2 else fc1_parts[0],
                u_max, M_tot, self.fc1_n, H, sk1, True, False, False,
            )
            mid_r = ws.dec_mid_bf16[:M_tot]
            self.ext.v43_swiglu_rht128_bf16_sk(
                fc1_parts[0], fc1_parts[1], self.s_mid, ws.n_hit_out, mid_r, self.swiglu_limit, sk1 == 2,
            )
            dec_gemm(
                mid_r, self.fc2_p0, self.fc2_sc, self.g_lut_f32,
                ws.dec_u_tier_fc2, ws.dec_u_loc_fc2, ws.dec_u_m0, ws.dec_u_mlen,
                ws.dec_n_tasks, st_i32, sw, out_f32,
                u_max, M_tot, H, self.I, sk2, False, True, True,
            )
            if wave_accum_f32 is not None:
                wave_accum_f32.add_(out_f32)
            else:
                output.copy_(out_f32)
            return output

        # Path A (SymVQ v1 / v2 fallback): T <= 4 — 1-launch ALL-5-tiers Unified Decode GEMV!
        if (not is_trellis_v3) and T <= 4 and self.gated and wave_accum_f32 is None:
            xr = ws.dec_xr_bf16[:T]
            out_f32 = ws.dec_out_f32[:T]
            self.ext.v43_rht128_bf16_zero(hidden_states, self.s_in, xr, out_f32)
            sk = 2 if T <= 2 else 1
            if sk == 2:
                fc1_buf = ws.dec_fc1_f32[:M_tot]
                fc1_buf.zero_()
            else:
                fc1_buf = ws.dec_fc1_bf16[:M_tot]
            if is_trellis:
                self.ext.v42_trellis_unified_decode_gemv(
                    xr, self.fc1_p0, self.fc1_sc, self.g_lut_f32,
                    ids_flat, w_flat, self.e_to_tier_fc1, self.e_to_loc_fc1, miss_arg, fc1_buf,
                    self.fc1_n, H, K_top, sk, True, False, False,
                )
            else:
                self.ext.v4_unified_decode_gemv(
                    xr, self.fc1_p0, self.fc1_p1, self.fc1_p2, self.fc1_sc, self.cb_mma, self.cb_scales,
                    ids_flat, w_flat, self.e_to_tier_fc1, self.e_to_loc_fc1, miss_arg, fc1_buf,
                    self.fc1_n, H, K_top, sk, True, False, False,
                )
            mid_r = swiglu_rht128_bf16(
                fc1_buf, self.H128, signs_1d=self.s_mid, limit=self.swiglu_limit, out=ws.dec_mid_bf16[:M_tot]
            )
            if is_trellis:
                self.ext.v42_trellis_unified_decode_gemv(
                    mid_r, self.fc2_p0, self.fc2_sc, self.g_lut_f32,
                    ids_flat, w_flat, self.e_to_tier_fc2, self.e_to_loc_fc2, miss_arg, out_f32,
                    H, self.I, K_top, sk, False, True, True,
                )
            else:
                self.ext.v4_unified_decode_gemv(
                    mid_r, self.fc2_p0, self.fc2_p1, self.fc2_p2, self.fc2_sc, self.cb_mma, self.cb_scales,
                    ids_flat, w_flat, self.e_to_tier_fc2, self.e_to_loc_fc2, miss_arg, out_f32,
                    H, self.I, K_top, sk, False, True, True,
                )
            if wave_accum_f32 is not None:
                wave_accum_f32.add_(out_f32)
            else:
                output.copy_(out_f32)
            return output

        # Path B-NVFP4: Dual-resident SM120/SM121 400-TFLOPS NVFP4 W4A4 prefill shadow (T >= 1024)
        if (
            self.nvfp4_shadow is not None
            and T >= self.nvfp4_prefill_min_t
            and wave_accum_f32 is None
            and not exact_no_miss
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
        ):
            return self.nvfp4_shadow.forward(hidden_states, topk_ids, topk_weights, output)

        # Path B: T > 16 (Prefill) & SymVQ T >= 5 — Warp-Parallel Task Builder + 1-Pass FWHT FP8 + Direct PTX MMA!
        ws.ensure_capacity(T)
        use_v45_fp8 = (
            is_trellis_v3
            and self.v3_prefill_fp8
            and self.v3_prefill_v45
            and T >= self.v3_v45_min_t
            and hasattr(self.ext, "v45_trellis_v3_fp8_mma_forward")
        )
        use_v45_red_bf16 = (
            use_v45_fp8
            and self.v3_prefill_red_bf16
            and wave_accum_f32 is None
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
        )
        use_v51_fp8_256 = (
            use_v45_fp8
            and self.v51_prefill_bm256
            and T >= 1024
            and hasattr(self.ext, "v51_trellis_v3_fp8_mma_256_forward")
        )
        if use_v51_fp8_256:
            bm_s, bm_l, thr = 128, 256, 128
        elif use_v45_fp8:
            bm_s, bm_l, thr = 128, 128, 128
        elif T <= 128:
            bm_s, bm_l, thr = 16, 16, 16
        elif T <= 512:
            bm_s, bm_l, thr = 16, 64, 16
        elif T <= 1024:
            bm_s, bm_l, thr = 32, 64, 32
        else:
            bm_s, bm_l, thr = 64, 128, 64

        st_i32 = ws.sorted_tok_i32[:M_tot]
        st_i64 = ws.sorted_tok_i64[:M_tot]
        sw = ws.sorted_w[:M_tot]
        inv_pos = ws.inv_pos[:M_tot]
        use_gather_reduce = (
            not use_v45_red_bf16
            and wave_accum_f32 is None
            and (H & 7) == 0
            and K_top <= 32
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and hasattr(self.ext, "v44_build_tier_tasks_inv")
        )
        if use_gather_reduce:
            self.ext.v44_build_tier_tasks_inv(
                ids_flat, w_flat,
                self.e_to_tier_fc1, self.e_to_loc_fc1,
                self.e_to_tier_fc2, self.e_to_loc_fc2,
                miss_arg, ws.n_hit_out,
                st_i32, st_i64, sw,
                ws.fc1_te, ws.fc1_tm0, ws.fc1_tml, ws.fc1_ntasks,
                ws.fc2_te, ws.fc2_tm0, ws.fc2_tml, ws.fc2_ntasks,
                inv_pos,
                self.E, K_top, bm_s, bm_l, thr,
            )
        else:
            self.ext.v4_build_tier_tasks(
                ids_flat, w_flat,
                self.e_to_tier_fc1, self.e_to_loc_fc1,
                self.e_to_tier_fc2, self.e_to_loc_fc2,
                miss_arg, ws.n_hit_out,
                st_i32, st_i64, sw,
                ws.fc1_te, ws.fc1_tm0, ws.fc1_tml, ws.fc1_ntasks,
                ws.fc2_te, ws.fc2_tm0, ws.fc2_tml, ws.fc2_ntasks,
                self.E, K_top, bm_s, bm_l, thr,
            )

        # Path B-v3 (Lex4 v3): Full BF16 x BF16 Blackwell PTX mma.m16n8k16 across all 7 tiers (2.0..5.0 bpw)!
        # Set LEX4_V3_PREFILL_FP8=1 to use 200-TFLOPS 7-tier FP8 mma.m16n8k32 for prefill (decode stays exact FP32 LUT).
        if is_trellis_v3 and not self.v3_prefill_fp8:
            hs_bf16 = hidden_states if hidden_states.dtype == torch.bfloat16 else hidden_states.to(torch.bfloat16)
            x_rht = ws.x_rht_bf16[:T]
            out_f32 = ws.out_f32[:T]
            zero_dst = ws.empty_f32 if (wave_accum_f32 is not None or use_gather_reduce) else out_f32
            self.ext.v43_rht128_bf16_zero(hs_bf16, self.s_in, x_rht, zero_dst)
            fc1_out = ws.fc1_out[:M_tot]
            for tid in range(7):
                cnt = self.counts_fc1[tid]
                if cnt == 0:
                    continue
                gx_s = min(M_tot, cnt) if bm_l != bm_s else min(M_tot, cnt + (M_tot + bm_s - 1) // bm_s)
                v44_trellis_v3_bf16_mma_grouped_moe(
                    x_rht, self.fc1_p0[tid], self.fc1_sc[tid], self.g_lut_bf16_u16,
                    ws.fc1_te[2 * tid], ws.fc1_tm0[2 * tid], ws.fc1_tml[2 * tid],
                    st_i32, sw, fc1_out, tier=tid, N=self.fc1_n, K=H, bm=bm_s,
                    gather_a=True, scale_out=False, num_tasks=ws.fc1_ntasks[2 * tid:2 * tid + 1],
                    max_grid_x=gx_s,
                )
                if bm_l != bm_s:
                    gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + bm_l - 1) // bm_l, ws.cap)
                    v44_trellis_v3_bf16_mma_grouped_moe(
                        x_rht, self.fc1_p0[tid], self.fc1_sc[tid], self.g_lut_bf16_u16,
                        ws.fc1_te[2 * tid + 1], ws.fc1_tm0[2 * tid + 1], ws.fc1_tml[2 * tid + 1],
                        st_i32, sw, fc1_out, tier=tid, N=self.fc1_n, K=H, bm=bm_l,
                        gather_a=True, scale_out=False, num_tasks=ws.fc1_ntasks[2 * tid + 1:2 * tid + 2],
                        max_grid_x=gx_l,
                    )

            mid_rht = ws.mid_rht_bf16[:M_tot]
            if self.gated:
                self.ext.v43_swiglu_rht128_bf16_sk(
                    fc1_out, fc1_out, self.s_mid, ws.n_hit_out, mid_rht, self.swiglu_limit, False,
                )
            else:
                self.ext.v43_rht128_bf16_zero(F.silu(fc1_out), self.s_mid, mid_rht, ws.empty_f32)

            fc2_out = ws.fc2_out[:M_tot]
            for tid in range(7):
                cnt = self.counts_fc2[tid]
                if cnt == 0:
                    continue
                gx_s = min(M_tot, cnt) if bm_l != bm_s else min(M_tot, cnt + (M_tot + bm_s - 1) // bm_s)
                v44_trellis_v3_bf16_mma_grouped_moe(
                    mid_rht, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_bf16_u16,
                    ws.fc2_te[2 * tid], ws.fc2_tm0[2 * tid], ws.fc2_tml[2 * tid],
                    st_i32, sw, fc2_out, tier=tid, N=H, K=self.I, bm=bm_s,
                    gather_a=False, scale_out=True, num_tasks=ws.fc2_ntasks[2 * tid:2 * tid + 1],
                    max_grid_x=gx_s,
                )
                if bm_l != bm_s:
                    gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + bm_l - 1) // bm_l, ws.cap)
                    v44_trellis_v3_bf16_mma_grouped_moe(
                        mid_rht, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_bf16_u16,
                        ws.fc2_te[2 * tid + 1], ws.fc2_tm0[2 * tid + 1], ws.fc2_tml[2 * tid + 1],
                        st_i32, sw, fc2_out, tier=tid, N=H, K=self.I, bm=bm_l,
                        gather_a=False, scale_out=True, num_tasks=ws.fc2_ntasks[2 * tid + 1:2 * tid + 2],
                        max_grid_x=gx_l,
                    )

            if wave_accum_f32 is not None:
                self.ext.v4_scatter_add_masked_f32(fc2_out, st_i32, ws.n_hit_out, wave_accum_f32)
            elif use_gather_reduce:
                self.ext.v44_gather_reduce_bf16(fc2_out, inv_pos, output, K_top)
            else:
                self.ext.v4_scatter_add_masked_f32(fc2_out, st_i32, ws.n_hit_out, out_f32)
                output.copy_(out_f32)
            return output

        x_fp8, x_sc = ws.x_fp8[:T], ws.x_sc[:T]
        if H <= 8192 and (H % 128 == 0) and hidden_states.dtype == torch.bfloat16:
            self.ext.v43_rht128_quant_fp8_1pass(hidden_states, self.s_in, x_fp8, x_sc)
        else:
            x_fp8, x_sc = rht128_quant_fp8_per_row(
                hidden_states, self.H128, self.s_in, out_fp8=x_fp8, out_sc=x_sc
            )
        fc1_out = ws.fc1_out[:M_tot]
        if use_v45_fp8:
            for tid in range(7):
                cnt = self.counts_fc1[tid]
                if cnt == 0:
                    continue
                gx_s = min(M_tot, cnt) if use_v51_fp8_256 else min(M_tot, cnt + (M_tot + 127) // 128)
                self.ext.v45_trellis_v3_fp8_mma_forward(
                    x_fp8, x_sc, self.fc1_p0[tid], self.fc1_sc[tid], self.g_lut_u8,
                    ws.fc1_te[2 * tid], ws.fc1_tm0[2 * tid], ws.fc1_tml[2 * tid],
                    ws.fc1_ntasks[2 * tid:2 * tid + 1], st_i32, sw, fc1_out,
                    tid, self.fc1_n, H, gx_s, self.g_scale, True, False, False,
                )
                if use_v51_fp8_256:
                    gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + 255) // 256, ws.cap)
                    self.ext.v51_trellis_v3_fp8_mma_256_forward(
                        x_fp8, x_sc, self.fc1_p0[tid], self.fc1_sc[tid], self.g_lut_u8,
                        ws.fc1_te[2 * tid + 1], ws.fc1_tm0[2 * tid + 1], ws.fc1_tml[2 * tid + 1],
                        ws.fc1_ntasks[2 * tid + 1:2 * tid + 2], st_i32, sw, fc1_out,
                        tid, self.fc1_n, H, gx_l, self.g_scale, True, False, False,
                    )
        else:
            n_fp8_tiers = 7 if is_trellis_v3 else 5
            trellis_fp8_fn = v44_trellis_v3_fp8_mma_grouped_moe if is_trellis_v3 else v42_trellis_mma_grouped_moe
            for tid in range(n_fp8_tiers):
                cnt = self.counts_fc1[tid]
                if cnt == 0:
                    continue
                gx_s = min(M_tot, cnt) if bm_l != bm_s else min(M_tot, cnt + (M_tot + bm_s - 1) // bm_s)
                if is_trellis:
                    trellis_fp8_fn(
                        x_fp8, x_sc, self.fc1_p0[tid], self.fc1_sc[tid], self.g_lut_u8,
                        ws.fc1_te[2 * tid], ws.fc1_tm0[2 * tid], ws.fc1_tml[2 * tid],
                        st_i32, sw, fc1_out, tier=tid, N=self.fc1_n, K=H, bm=bm_s,
                        gather_a=True, scale_out=False, num_tasks=ws.fc1_ntasks[2 * tid:2 * tid + 1],
                        max_grid_x=gx_s, g_scale=self.g_scale,
                    )
                    if bm_l != bm_s:
                        gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + bm_l - 1) // bm_l, ws.cap)
                        trellis_fp8_fn(
                            x_fp8, x_sc, self.fc1_p0[tid], self.fc1_sc[tid], self.g_lut_u8,
                            ws.fc1_te[2 * tid + 1], ws.fc1_tm0[2 * tid + 1], ws.fc1_tml[2 * tid + 1],
                            st_i32, sw, fc1_out, tier=tid, N=self.fc1_n, K=H, bm=bm_l,
                            gather_a=True, scale_out=False, num_tasks=ws.fc1_ntasks[2 * tid + 1:2 * tid + 2],
                            max_grid_x=gx_l, g_scale=self.g_scale,
                        )
                else:
                    cbs = self.cb_scales[tid]
                    v4_mma_grouped_moe(
                        x_fp8, x_sc, self.fc1_p0[tid], self.fc1_p1[tid], self.fc1_p2[tid], self.fc1_sc[tid],
                        self.cb_mma[tid], ws.fc1_te[2 * tid], ws.fc1_tm0[2 * tid], ws.fc1_tml[2 * tid],
                        st_i32, sw, fc1_out, tier=tid, N=self.fc1_n, K=H, bm=bm_s,
                        gather_a=True, scale_out=False, num_tasks=ws.fc1_ntasks[2 * tid:2 * tid + 1],
                        max_grid_x=gx_s, cb_scale=cbs,
                    )
                    if bm_l != bm_s:
                        gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + bm_l - 1) // bm_l, ws.cap)
                        v4_mma_grouped_moe(
                            x_fp8, x_sc, self.fc1_p0[tid], self.fc1_p1[tid], self.fc1_p2[tid], self.fc1_sc[tid],
                            self.cb_mma[tid], ws.fc1_te[2 * tid + 1], ws.fc1_tm0[2 * tid + 1], ws.fc1_tml[2 * tid + 1],
                            st_i32, sw, fc1_out, tier=tid, N=self.fc1_n, K=H, bm=bm_l,
                            gather_a=True, scale_out=False, num_tasks=ws.fc1_ntasks[2 * tid + 1:2 * tid + 2],
                            max_grid_x=gx_l, cb_scale=cbs,
                        )

        m_fp8, m_sc = ws.m_fp8[:M_tot], ws.m_sc[:M_tot]
        if self.I <= 8192 and (self.I % 128 == 0) and fc1_out.dtype == torch.bfloat16:
            self.ext.v43_swiglu_rht128_quant_fp8_1pass(fc1_out, self.s_mid, m_fp8, m_sc, self.swiglu_limit)
        else:
            m_fp8, m_sc = swiglu_rht128_quant_fp8_per_row(
                fc1_out, self.H128, signs_1d=self.s_mid, limit=self.swiglu_limit,
                out_fp8=m_fp8, out_sc=m_sc,
            )
        if use_v45_red_bf16:
            output.zero_()
            for tid in range(7):
                cnt = self.counts_fc2[tid]
                if cnt == 0:
                    continue
                gx_s = min(M_tot, cnt) if use_v51_fp8_256 else min(M_tot, cnt + (M_tot + 127) // 128)
                self.ext.v45_trellis_v3_fp8_mma_forward(
                    m_fp8, m_sc, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_u8,
                    ws.fc2_te[2 * tid], ws.fc2_tm0[2 * tid], ws.fc2_tml[2 * tid],
                    ws.fc2_ntasks[2 * tid:2 * tid + 1], st_i32, sw, output,
                    tid, H, self.I, gx_s, self.g_scale, False, True, True,
                )
                if use_v51_fp8_256:
                    gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + 255) // 256, ws.cap)
                    self.ext.v51_trellis_v3_fp8_mma_256_forward(
                        m_fp8, m_sc, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_u8,
                        ws.fc2_te[2 * tid + 1], ws.fc2_tm0[2 * tid + 1], ws.fc2_tml[2 * tid + 1],
                        ws.fc2_ntasks[2 * tid + 1:2 * tid + 2], st_i32, sw, output,
                        tid, H, self.I, gx_l, self.g_scale, False, True, True,
                    )
            return output

        fc2_out = ws.fc2_out[:M_tot]
        if use_v45_fp8:
            for tid in range(7):
                cnt = self.counts_fc2[tid]
                if cnt == 0:
                    continue
                gx_s = min(M_tot, cnt) if use_v51_fp8_256 else min(M_tot, cnt + (M_tot + 127) // 128)
                self.ext.v45_trellis_v3_fp8_mma_forward(
                    m_fp8, m_sc, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_u8,
                    ws.fc2_te[2 * tid], ws.fc2_tm0[2 * tid], ws.fc2_tml[2 * tid],
                    ws.fc2_ntasks[2 * tid:2 * tid + 1], st_i32, sw, fc2_out,
                    tid, H, self.I, gx_s, self.g_scale, False, True, False,
                )
                if use_v51_fp8_256:
                    gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + 255) // 256, ws.cap)
                    self.ext.v51_trellis_v3_fp8_mma_256_forward(
                        m_fp8, m_sc, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_u8,
                        ws.fc2_te[2 * tid + 1], ws.fc2_tm0[2 * tid + 1], ws.fc2_tml[2 * tid + 1],
                        ws.fc2_ntasks[2 * tid + 1:2 * tid + 2], st_i32, sw, fc2_out,
                        tid, H, self.I, gx_l, self.g_scale, False, True, False,
                    )
        else:
            for tid in range(n_fp8_tiers):
                cnt = self.counts_fc2[tid]
                if cnt == 0:
                    continue
                gx_s = min(M_tot, cnt) if bm_l != bm_s else min(M_tot, cnt + (M_tot + bm_s - 1) // bm_s)
                if is_trellis:
                    trellis_fp8_fn(
                        m_fp8, m_sc, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_u8,
                        ws.fc2_te[2 * tid], ws.fc2_tm0[2 * tid], ws.fc2_tml[2 * tid],
                        st_i32, sw, fc2_out, tier=tid, N=H, K=self.I, bm=bm_s,
                        gather_a=False, scale_out=True, num_tasks=ws.fc2_ntasks[2 * tid:2 * tid + 1],
                        max_grid_x=gx_s, g_scale=self.g_scale,
                    )
                    if bm_l != bm_s:
                        gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + bm_l - 1) // bm_l, ws.cap)
                        trellis_fp8_fn(
                            m_fp8, m_sc, self.fc2_p0[tid], self.fc2_sc[tid], self.g_lut_u8,
                            ws.fc2_te[2 * tid + 1], ws.fc2_tm0[2 * tid + 1], ws.fc2_tml[2 * tid + 1],
                            st_i32, sw, fc2_out, tier=tid, N=H, K=self.I, bm=bm_l,
                            gather_a=False, scale_out=True, num_tasks=ws.fc2_ntasks[2 * tid + 1:2 * tid + 2],
                            max_grid_x=gx_l, g_scale=self.g_scale,
                        )
                else:
                    cbs = self.cb_scales[tid]
                    v4_mma_grouped_moe(
                        m_fp8, m_sc, self.fc2_p0[tid], self.fc2_p1[tid], self.fc2_p2[tid], self.fc2_sc[tid],
                        self.cb_mma[tid], ws.fc2_te[2 * tid], ws.fc2_tm0[2 * tid], ws.fc2_tml[2 * tid],
                        st_i32, sw, fc2_out, tier=tid, N=H, K=self.I, bm=bm_s,
                        gather_a=False, scale_out=True, num_tasks=ws.fc2_ntasks[2 * tid:2 * tid + 1],
                        max_grid_x=gx_s, cb_scale=cbs,
                    )
                    if bm_l != bm_s:
                        gx_l = min(min(M_tot // (thr + 1) + 1, cnt) + (M_tot + bm_l - 1) // bm_l, ws.cap)
                        v4_mma_grouped_moe(
                            m_fp8, m_sc, self.fc2_p0[tid], self.fc2_p1[tid], self.fc2_p2[tid], self.fc2_sc[tid],
                            self.cb_mma[tid], ws.fc2_te[2 * tid + 1], ws.fc2_tm0[2 * tid + 1], ws.fc2_tml[2 * tid + 1],
                            st_i32, sw, fc2_out, tier=tid, N=H, K=self.I, bm=bm_l,
                            gather_a=False, scale_out=True, num_tasks=ws.fc2_ntasks[2 * tid + 1:2 * tid + 2],
                            max_grid_x=gx_l, cb_scale=cbs,
                        )

        if wave_accum_f32 is not None:
            self.ext.v4_scatter_add_masked_f32(fc2_out, st_i32, ws.n_hit_out, wave_accum_f32)
        elif use_gather_reduce:
            self.ext.v44_gather_reduce_bf16(fc2_out, inv_pos, output, K_top)
        else:
            # Always use masked FP32 scatter-add (higher precision than BF16 index_add_ AND safe
            # when vLLM warmup passes padded/sentinel topk_ids leaving n_hit < M_tot!).
            out_f32 = ws.out_f32[:T]
            out_f32.zero_()
            self.ext.v4_scatter_add_masked_f32(fc2_out, st_i32, ws.n_hit_out, out_f32)
            output.copy_(out_f32)
        return output


def load_lex4_manifest(model_dir: str | Path) -> dict[str, Any]:
    p = Path(model_dir) / "lex4-manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing Lexicon v4 manifest: {p}")
    return json.loads(p.read_text())
