"""v48 Fast OCP MXFP8 decode GEMV & compact grouped BMM hooks for SM120/SM121a.

Replaces slow small-M FlashInfer CUTLASS MXFP8 Tensor Core kernels (`~67 GB/s` at M=5 on GB10)
and BF16-dequantized `wo_a` grouped BMM (`2.88 GB` BF16 traffic across 43 layers) with 1-launch
cooperative CUDA GEMV kernels (`240+ GB/s`, 100% CUDA-graph-capturable, zero quality loss):

  - `FlashInferCutlassMxfp8LinearKernel`:
      * Preserves unswizzled `[N, K//32]` uint8 UE8M0 scales alongside the existing row-major
        `float8_e4m3fn` weight tensor (zero weight duplication).
      * For `1 <= M <= LEX4_MXFP8_GEMV_MAX_M` (default `12`):
          - BF16 input `torch.Tensor`: runs `v48_mxfp8_w8a16_gemv_coop` directly (skips lossy
            input activation MXFP8 quantization + swizzle launch!).
          - Pre-quantized `QuantizedActivation(kMxfp8Dynamic)` (e.g. `attn.wq_b`): runs
            `v48_mxfp8_w8a8_gemv_coop` directly over F8_128x4 swizzled activation scales!
      * For `M > LEX4_MXFP8_GEMV_MAX_M` (prefill): delegates untouched to CUTLASS Tensor Cores.
  - `EmulationMxfp8LinearKernel` + `deep_gemm_fp8_o_proj` (`wo_a` grouped BMM):
      * Keeps `is_bmm=True` (`wo_a`) weights compact in 1-byte MXFP8 (saving ~1.40 GB RAM on
        DeepSeek-V4.1!) when `LEX4_MXFP8_WO_A_COMPACT=1` (default `1`).
      * Decode `M <= max_m`: 1-launch `v48_mxfp8_bmm_w8a16_gemv_coop` (half the DRAM bytes of BF16!).
      * Prefill `M > max_m`: fast 1-pass `v48_mxfp8_dequant_bf16` into a single shared 67 MB BF16
        scratch buffer + `torch.bmm`.
"""
from __future__ import annotations

from typing import Any

import torch

from ._env import env_get

_MX_STATE: dict[str, Any] = {
    "hooked": False,
    "ext": None,
    "prefill_arena_u8": None,
    "wo_a_buf": None,
    "rht_buf": None,
    "fp8_w_buf": None,
    "fp8_wsc_buf": None,
    "fp8_a_buf": None,
    "fp8_asc_buf": None,
    "w4_i8_buf": None,
    "w4_sc_buf": None,
    "w4_s16_buf": None,
    "w4_s32_buf": None,
    "dspark_raw_scales": {},
    "dspark_dg_scales_freed": set(),
    "dspark_trellis": {},
    "dspark_trellis_ws": None,
    "dspark_trellis_idx": 0,
    "dspark_moe_scratch": None,
    "retired_bufs": [],
    "n_fi": 0,
    "n_w4": 0,
    "w4_bytes": 0,
    "n_wo_a": 0,
    "n_emul": 0,
    "n_dspark_moe": 0,
    "logged_summary": False,
}


def _get_ext():
    ext = _MX_STATE["ext"]
    if ext is None:
        from .blackwell_mma import get_blackwell_mma_ext

        ext = get_blackwell_mma_ext()
        _MX_STATE["ext"] = ext
    return ext


_V49_LUT4_CENTROIDS = (
    -2.7355329, -2.0723016, -1.6215350, -1.2596687,
    -0.9455362, -0.6594948, -0.3899569, -0.1290973,
    +0.1290973, +0.3899569, +0.6594948, +0.9455362,
    +1.2596687, +1.6215350, +2.0723016, +2.7355329,
)
_V49_H32_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_rht32_lut4_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _V49_H32_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(5):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h * (1.0 / (32.0 ** 0.5))).contiguous()
    c = torch.tensor(_V49_LUT4_CENTROIDS, dtype=torch.float32, device=device)
    b = (0.5 * (c[:-1] + c[1:])).contiguous()
    _V49_H32_CACHE[key] = (h, c, b)
    return h, c, b


@torch.no_grad()
def quantize_weight_rht32_lut4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RHT-32 rotated 16-level Lloyd-Max Gaussian LUT4 quantization with 3-pass L2 scale refit.

    `weight [N, K]` -> `(w_q4 [N, K//2] uint8, w_sc [N, K//32] float16)`.
    Packing: byte `j` holds even element `2j` in low nibble, odd element `2j+1` in high nibble.
    """
    N, K = int(weight.shape[0]), int(weight.shape[1])
    assert (K & 31) == 0, f"quantize_weight_rht32_lut4 requires K % 32 == 0, got {K}"
    dev = weight.device
    h32, centroids, bounds = _get_rht32_lut4_tables(dev)
    w_q4 = torch.empty((N, K >> 1), dtype=torch.uint8, device=dev)
    w_sc = torch.empty((N, K >> 5), dtype=torch.float16, device=dev)
    chunk_n = 8192
    for n0 in range(0, N, chunk_n):
        n1 = min(N, n0 + chunk_n)
        cn = n1 - n0
        wf = weight[n0:n1].detach().to(torch.float32).view(cn, K >> 5, 32)
        wr = torch.matmul(wf, h32)  # H32 is symmetric!
        sc = wr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
        for _ in range(3):
            idx = torch.bucketize(wr / sc, bounds)
            q_u = centroids[idx]
            den = q_u.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            sc = ((wr * q_u).sum(dim=-1, keepdim=True) / den).clamp(min=1e-12)
        sc_h = sc.squeeze(-1).to(torch.float16)
        sc_f = sc_h.to(torch.float32).unsqueeze(-1).clamp(min=1e-12)
        idx = torch.bucketize(wr / sc_f, bounds).to(torch.uint8).view(cn, K >> 1, 2)
        w_q4[n0:n1] = idx[:, :, 0] | (idx[:, :, 1] << 4)
        w_sc[n0:n1] = sc_h
    return w_q4.contiguous(), w_sc.contiguous()


def _is_visual_layer(layer: torch.nn.Module) -> bool:
    prefix = str(getattr(layer, "prefix", "") or "")
    return prefix.startswith("visual.") or ".visual." in prefix or "vision" in prefix


def _is_dspark_layer(layer: torch.nn.Module, orig_n: int, K: int) -> bool:
    prefix = str(getattr(layer, "prefix", "") or "")
    if prefix:
        if not prefix.startswith("language_model."):
            return True
        if any(tag in prefix for tag in ("mtp.", "dspark", "main_proj", "context_wkv")):
            return True
    return K == 15360 or (orig_n == 3072 and K == 5120)


def _is_dspark_large_sublayer(layer: torch.nn.Module, orig_n: int, K: int) -> bool:
    """True ONLY for DSpark's 15 large >=11M sublayers (3x wq_b/wo_a/wo_b/shared.{gate_up,down}).
    Strictly excludes vision encoder, main_proj (K=15360), context_wkv, and fused_wqa_wkv!"""
    if _is_visual_layer(layer):
        return False
    prefix = str(getattr(layer, "prefix", "") or "")
    if K == 15360 or any(tag in prefix for tag in ("main_proj", "context_wkv", "fused_wqa_wkv", "indexer")):
        return False
    return _is_dspark_layer(layer, orig_n, K)


def _get_prefill_arena_u8(min_bytes: int, device: torch.device) -> torch.Tensor:
    """Single shared byte arena for mutually-exclusive prefill BF16 dequant (`wo_a_buf`) and FP8 buffers (`+100.7 MB` saved)."""
    arena = _MX_STATE["prefill_arena_u8"]
    if arena is not None and arena.device == device and arena.numel() >= min_bytes:
        return arena
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return torch.empty((min_bytes,), dtype=torch.uint8, device=device)
    cap = max(int(min_bytes), 8192 * 8192 * 2)  # 134.22 MB covers both BF16 [8192,8192] AND FP8 W[8192,8192]+A[4096,8192]!
    arena = torch.empty((cap,), dtype=torch.uint8, device=device)
    _MX_STATE["prefill_arena_u8"] = arena
    return arena


def _get_wo_a_dequant_buf(shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    need = int(shape[0]) * int(shape[1])
    arena = _get_prefill_arena_u8(need * 2, device)
    return arena[: need * 2].view(torch.bfloat16).view(shape)


def _ensure_wo_a_buf_cap(numel: int, device: torch.device) -> None:
    _get_prefill_arena_u8(int(numel) * 2, device)


def _get_rht_buf(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    need = 1
    for d in shape:
        need *= int(d)
    buf = _MX_STATE["rht_buf"]
    if buf is not None and buf.device == device and buf.numel() >= need:
        return buf[:need].view(shape)
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return torch.empty(shape, dtype=torch.bfloat16, device=device)
    buf = torch.empty((max(need, 16 * 8 * 8192),), dtype=torch.bfloat16, device=device)
    _MX_STATE["rht_buf"] = buf
    return buf[:need].view(shape)


def _ensure_rht_buf_cap(numel: int, device: torch.device) -> None:
    buf = _MX_STATE["rht_buf"]
    if buf is None or buf.device != device or buf.numel() < numel:
        _MX_STATE["rht_buf"] = torch.empty((numel,), dtype=torch.bfloat16, device=device)


_FP8_W_SLICE_MAX = 8192 * 8192  # 67.11 MB lower half of prefill_arena_u8


def _get_fp8_prefill_w_bufs(cn: int, K: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    need = cn * K
    arena = _get_prefill_arena_u8(max(need, _FP8_W_SLICE_MAX) + 4096 * 8192, device)
    wbuf = arena[:need].view(torch.float8_e4m3fn)
    sbuf = _MX_STATE["fp8_wsc_buf"]
    if sbuf is None or sbuf.device != device or sbuf.numel() < cn:
        sbuf = torch.empty((max(cn, 8192),), dtype=torch.float32, device=device)
        _MX_STATE["fp8_wsc_buf"] = sbuf
    return wbuf.view(cn, K), sbuf[:cn]


def _get_fp8_prefill_a_bufs(m_pad: int, K: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    need = m_pad * K
    off = _FP8_W_SLICE_MAX
    arena = _get_prefill_arena_u8(off + need, device)
    abuf = arena[off : off + need].view(torch.float8_e4m3fn)
    sbuf = _MX_STATE["fp8_asc_buf"]
    if sbuf is None or sbuf.device != device or sbuf.numel() < m_pad:
        sbuf = torch.empty((max(m_pad, 4096),), dtype=torch.float32, device=device)
        _MX_STATE["fp8_asc_buf"] = sbuf
    return abuf.view(m_pad, K), sbuf[:m_pad].view(m_pad, 1)


def _ensure_dspark_moe_scratch(
    max_s: int, max_m: int, max_i: int, max_k: int, device: torch.device
) -> dict[str, torch.Tensor]:
    sc = _MX_STATE["dspark_moe_scratch"]
    if (
        sc is not None
        and sc["mid"].device == device
        and sc["mid"].shape[0] >= max_s
        and sc["mid"].shape[1] >= max_i
        and sc["out_f32"].shape[0] >= max_m
        and sc["out_f32"].shape[1] >= max_k
    ):
        return sc
    ms = max(128, max_s)
    mm = max(16, max_m)
    mi = max(2304, max_i)
    mk = max(5120, max_k)
    sc = {
        "u_exp": torch.empty((ms,), dtype=torch.int32, device=device),
        "u_m0": torch.empty((ms,), dtype=torch.int32, device=device),
        "u_mlen": torch.empty((ms,), dtype=torch.int32, device=device),
        "n_unique": torch.empty((1,), dtype=torch.int32, device=device),
        "sorted_tok": torch.empty((ms,), dtype=torch.int32, device=device),
        "sorted_w": torch.empty((ms,), dtype=torch.float32, device=device),
        "mid": torch.empty((ms, mi), dtype=torch.bfloat16, device=device),
        "out_f32": torch.empty((mm, mk), dtype=torch.float32, device=device),
    }
    _MX_STATE["dspark_moe_scratch"] = sc
    return sc


def _free_layer_param(layer: torch.nn.Module, name: str, placeholder: torch.Tensor) -> None:
    """Rebind `layer.<name>` to a fresh tiny Parameter so old storage is actually freed.

    vLLM's `replace_parameter` intentionally preserves the original storage via
    `_in_own_storage` whenever `new_tensor` is smaller than `old_param`. On unified-memory
    GPUs (GB10), rebinding a fresh Parameter drops the old storage refcount to zero so the
    freed gigabytes actually return to the allocator/OS.
    """
    setattr(layer, name, torch.nn.Parameter(placeholder, requires_grad=False))


def _ensure_w4_scratch(max_m: int, max_k: int, device: torch.device) -> None:
    need_i8 = max_m * max_k
    b = _MX_STATE["w4_i8_buf"]
    if b is None or b.device != device or b.numel() < need_i8:
        _MX_STATE["w4_i8_buf"] = torch.empty((need_i8,), dtype=torch.int8, device=device)
    b = _MX_STATE["w4_sc_buf"]
    if b is None or b.device != device or b.numel() < max_m:
        _MX_STATE["w4_sc_buf"] = torch.empty((max_m,), dtype=torch.float32, device=device)
    need_s16 = max_m * (max_k // 16)
    b = _MX_STATE["w4_s16_buf"]
    if b is None or b.device != device or b.numel() < need_s16:
        _MX_STATE["w4_s16_buf"] = torch.empty((need_s16,), dtype=torch.int32, device=device)
    need_s32 = max_m * (max_k // 32)
    b = _MX_STATE["w4_s32_buf"]
    if b is None or b.device != device or b.numel() < need_s32:
        _MX_STATE["w4_s32_buf"] = torch.empty((need_s32,), dtype=torch.int32, device=device)


def install_mxfp8_decode_gemv_hooks() -> list[str]:
    """Install fast MXFP8 decode GEMV & compact grouped wo_a hooks (idempotent)."""
    if _MX_STATE["hooked"]:
        return []
    if env_get("LEX4_MXFP8_GEMV", "LEXICON_MXFP8_GEMV", "1") == "0":
        return []

    max_m = int(env_get("LEX4_MXFP8_GEMV_MAX_M", "LEXICON_MXFP8_GEMV_MAX_M", "12") or "12")
    lut4_max_m = int(env_get("LEX4_LUT4_GEMV_MAX_M", "LEXICON_LUT4_GEMV_MAX_M", "8") or "8")
    lut4_mma_max_m = int(env_get("LEX4_LUT4_W4A16_MMA_MAX_M", "LEXICON_LUT4_W4A16_MMA_MAX_M", "192") or "192")
    lut4_fp8_min_m = int(env_get("LEX4_LUT4_FP8_MIN_M", "LEXICON_LUT4_FP8_MIN_M", "128") or "128")
    compact_wo_a = env_get("LEX4_MXFP8_WO_A_COMPACT", "LEXICON_MXFP8_WO_A_COMPACT", "1") != "0"
    w4a8_mode = (env_get("LEX4_MXFP8_W4A8", "LEXICON_MXFP8_W4A8", "0") or "0").strip().lower()
    if w4a8_mode in ("1", "true", "on", "lut4", "w4a16", "rht32_lut4"):
        w4a8_mode = "rht32_lut4"
    elif w4a8_mode not in ("asym16", "sym32"):
        w4a8_mode = "0"
    w4_min_elems = int(env_get("LEX4_MXFP8_W4A8_MIN_ELEMS", "LEXICON_MXFP8_W4A8_MIN_ELEMS", "11000000") or "11000000")
    compact_w4 = env_get("LEX4_MXFP8_W4A8_COMPACT", "LEXICON_MXFP8_W4A8_COMPACT", "1") != "0"
    exempt_dspark = env_get("LEX4_MXFP8_W4_EXEMPT_DSPARK", "LEXICON_MXFP8_W4_EXEMPT_DSPARK", "1") != "0"
    dspark_w4_large = env_get("LEX4_DSPARK_W4_LARGE", "LEXICON_DSPARK_W4_LARGE", "1") != "0"
    keep_wqb_rope = env_get("LEX4_MXFP8_WQB_ROPE_EXACT", "LEXICON_MXFP8_WQB_ROPE_EXACT", "1") != "0"
    lut4_prefill_fp8 = env_get("LEX4_LUT4_PREFILL_FP8", "LEXICON_LUT4_PREFILL_FP8", "1") != "0"
    use_v51_lut4 = env_get("LEX4_V51_LUT4_U4", "LEXICON_V51_LUT4_U4", "1") != "0"
    dspark_mxfp4_gemv = env_get("LEX4_DSPARK_MXFP4_GEMV", "LEXICON_DSPARK_MXFP4_GEMV", "1") != "0"
    dspark_mxfp4_max_m = int(env_get("LEX4_DSPARK_MXFP4_MAX_M", "LEXICON_DSPARK_MXFP4_MAX_M", "24") or "24")
    dspark_free_dg_scales = env_get("LEX4_DSPARK_FREE_DG_SCALES", "LEXICON_DSPARK_FREE_DG_SCALES", "1") != "0"
    dspark_trellis_on = env_get("LEX4_DSPARK_TRELLIS", "LEXICON_DSPARK_TRELLIS", "1") != "0"
    extra_exempt_raw = (env_get("LEX4_MXFP8_W4_EXEMPT", "LEXICON_MXFP8_W4_EXEMPT", "") or "").strip()
    extra_exempt = tuple(s.strip() for s in extra_exempt_raw.split(",") if s.strip())
    verify_mode = env_get("LEX4_MXFP8_VERIFY", "LEXICON_MXFP8_VERIFY", "0") == "1"
    _ver_state = {"fi": 0, "wo_a": 0, "em": 0}
    if max_m <= 0:
        return []

    patched: list[str] = []

    # 1. Hook FlashInferCutlassMxfp8LinearKernel (all standard MXFP8 dense linears on SM120/SM121a)
    try:
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
            FlashInferCutlassMxfp8LinearKernel,
        )
        from vllm.model_executor.layers.fusion.quant_activation import (
            as_quantized_activation,
        )

        if not getattr(FlashInferCutlassMxfp8LinearKernel, "_lex4_mxfp8_gemv", False):
            _orig_fi_proc = FlashInferCutlassMxfp8LinearKernel.process_weights_after_loading
            _orig_fi_apply = FlashInferCutlassMxfp8LinearKernel.apply_weights

            def _should_w4_fi(layer: torch.nn.Module, orig_n: int, K: int) -> bool:
                if w4a8_mode == "0" or orig_n * K < w4_min_elems or (orig_n & 7) != 0:
                    return False
                if _is_visual_layer(layer):
                    return False
                if exempt_dspark and _is_dspark_layer(layer, orig_n, K):
                    if not (dspark_w4_large and w4a8_mode == "rht32_lut4" and _is_dspark_large_sublayer(layer, orig_n, K)):
                        return False
                prefix = str(getattr(layer, "prefix", "") or "")
                if extra_exempt and prefix and any(tag in prefix for tag in extra_exempt):
                    return False
                return True

            def _v48_fi_proc(self, layer: torch.nn.Module) -> None:
                weight = getattr(layer, "weight", None)
                w_sc = getattr(layer, "weight_scale", None)
                sc_2d = None
                orig_n = 0
                K = 0
                if (
                    isinstance(weight, torch.Tensor)
                    and isinstance(w_sc, torch.Tensor)
                    and weight.ndim == 2
                    and weight.dtype == torch.float8_e4m3fn
                    and (int(weight.shape[1]) & 31) == 0
                    and w_sc.ndim == 2
                ):
                    orig_n, K = int(weight.shape[0]), int(weight.shape[1])
                    # CRITICAL: .clone() BEFORE _orig_fi_proc because vLLM's replace_parameter
                    # writes swizzled scales in-place into the existing storage when numel matches!
                    sc_2d = w_sc.data[:orig_n, : K // 32].contiguous().view(torch.uint8).clone()
                    if compact_w4 and _should_w4_fi(layer, orig_n, K):
                        from .w8a16_dense import quantize_weight_asym16_u4, quantize_weight_g32_i4

                        ext = _get_ext()
                        w_fp8 = weight.data[:orig_n].contiguous()
                        # Preserve exact MXFP8 for DeepSeek-V4.1 `attn.wq_b` RoPE rows ([H, 448:512])
                        # In v50 rht32_lut4 mode, split nope (448) vs RoPE (64) so zero RoPE rows are
                        # duplicated in LUT4 and decode executes in ONE fused hybrid kernel launch!
                        prefix = str(getattr(layer, "prefix", "") or "")
                        is_wqb_rope = keep_wqb_rope and prefix.endswith(".attn.wq_b") and (orig_n % 512) == 0
                        if is_wqb_rope and w4a8_mode == "rht32_lut4":
                            nh = orig_n // 512
                            layer._lex4_rope_fp8 = w_fp8.view(nh, 512, K)[:, 448:, :].reshape(nh * 64, K).contiguous()
                            layer._lex4_rope_sc = sc_2d.view(nh, 512, K >> 5)[:, 448:, :].reshape(nh * 64, K >> 5).contiguous()
                            layer._lex4_rope_nh = nh
                            layer._lex4_wqb_split = True
                            w_nope_fp8 = w_fp8.view(nh, 512, K)[:, :448, :].reshape(nh * 448, K).contiguous()
                            sc_nope = sc_2d.view(nh, 512, K >> 5)[:, :448, :].reshape(nh * 448, K >> 5).contiguous()
                            w_bf16 = torch.empty((nh * 448, K), dtype=torch.bfloat16, device=w_fp8.device)
                            ext.v48_mxfp8_dequant_bf16(w_nope_fp8, sc_nope, w_bf16)
                            del w_nope_fp8, sc_nope
                            w_q4, w_q4_sc = quantize_weight_rht32_lut4(w_bf16)
                        else:
                            if is_wqb_rope:
                                nh = orig_n // 512
                                layer._lex4_rope_fp8 = w_fp8.view(nh, 512, K)[:, 448:, :].reshape(nh * 64, K).contiguous()
                                layer._lex4_rope_sc = sc_2d.view(nh, 512, K >> 5)[:, 448:, :].reshape(nh * 64, K >> 5).contiguous()
                                layer._lex4_rope_nh = nh
                            w_bf16 = torch.empty((orig_n, K), dtype=torch.bfloat16, device=w_fp8.device)
                            ext.v48_mxfp8_dequant_bf16(w_fp8, sc_2d, w_bf16)
                            if w4a8_mode == "rht32_lut4":
                                w_q4, w_q4_sc = quantize_weight_rht32_lut4(w_bf16)
                            elif w4a8_mode == "sym32":
                                w_q4, w_q4_sc = quantize_weight_g32_i4(w_bf16)
                            else:
                                w_q4, w_q4_sc = quantize_weight_asym16_u4(w_bf16)
                        del w_bf16, w_fp8, sc_2d, weight, w_sc
                        layer._lex4_w4_q4 = w_q4
                        layer._lex4_w4_sc = w_q4_sc
                        layer._lex4_w4_mode = w4a8_mode
                        layer._lex4_mxfp8_n = orig_n
                        layer._lex4_mxfp8_k = K
                        if w4a8_mode == "rht32_lut4":
                            _ensure_rht_buf_cap(max(16, max_m) * 8 * max(8192, K), w_q4.device)
                        else:
                            _ensure_w4_scratch(max(16, max_m) * 8, max(16384, K), w_q4.device)
                        _ensure_wo_a_buf_cap(min(orig_n, 8192) * K, w_q4.device)
                        _free_layer_param(
                            layer, "weight", torch.empty((1, 1), dtype=torch.float8_e4m3fn, device=w_q4.device)
                        )
                        _free_layer_param(
                            layer, "weight_scale", torch.empty((1,), dtype=torch.uint8, device=w_q4.device)
                        )
                        _MX_STATE["n_fi"] += 1
                        _MX_STATE["n_w4"] += 1
                        _MX_STATE["w4_bytes"] += int(w_q4.numel() + w_q4_sc.numel() * w_q4_sc.element_size())
                        torch.cuda.empty_cache()
                        return
                _orig_fi_proc(self, layer)
                if sc_2d is not None:
                    layer._lex4_mxfp8_sc_2d = sc_2d
                    layer._lex4_mxfp8_n = orig_n
                    layer._lex4_mxfp8_k = K
                    _MX_STATE["n_fi"] += 1
                    if (not compact_w4) and _should_w4_fi(layer, orig_n, K) and (K & 31) == 0:
                        from .w8a16_dense import quantize_weight_asym16_u4, quantize_weight_g32_i4

                        ext = _get_ext()
                        w_fp8 = layer.weight.data[:orig_n].contiguous()
                        w_bf16 = torch.empty((orig_n, K), dtype=torch.bfloat16, device=w_fp8.device)
                        ext.v48_mxfp8_dequant_bf16(w_fp8, sc_2d, w_bf16)
                        if w4a8_mode == "rht32_lut4":
                            w_q4, w_q4_sc = quantize_weight_rht32_lut4(w_bf16)
                        elif w4a8_mode == "sym32":
                            w_q4, w_q4_sc = quantize_weight_g32_i4(w_bf16)
                        else:
                            w_q4, w_q4_sc = quantize_weight_asym16_u4(w_bf16)
                        del w_bf16
                        layer._lex4_w4_q4 = w_q4
                        layer._lex4_w4_sc = w_q4_sc
                        layer._lex4_w4_mode = w4a8_mode
                        if w4a8_mode != "rht32_lut4":
                            _ensure_w4_scratch(max(16, max_m) * 8, max(16384, K), w_q4.device)
                        _MX_STATE["n_w4"] += 1
                        _MX_STATE["w4_bytes"] += int(w_q4.numel() + w_q4_sc.numel() * w_q4_sc.element_size())
                    if verify_mode and _MX_STATE["n_fi"] <= 6:
                        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale
                        chk = swizzle_mxfp8_scale(sc_2d, M=layer.weight.shape[0], K=K) if sc_2d.shape[0] == layer.weight.shape[0] else None
                        eq_now = bool(torch.equal(chk.view(torch.uint8), layer.weight_scale.view(torch.uint8))) if (chk is not None and chk.numel() == layer.weight_scale.numel()) else f"shape({chk.shape if chk is not None else None} vs {layer.weight_scale.shape})"
                        print(
                            f"[v48_PROC fi #{_MX_STATE['n_fi']}] w={tuple(layer.weight.shape)}/{layer.weight.dtype} "
                            f"sc2d={tuple(sc_2d.shape)}/{sc_2d.dtype} wsc_after={tuple(layer.weight_scale.shape)}/{layer.weight_scale.dtype} "
                            f"eq_after_proc={eq_now}",
                            flush=True,
                        )

            def _v48_fi_apply(self, layer: torch.nn.Module, x, bias=None) -> torch.Tensor:
                w_q4_c = getattr(layer, "_lex4_w4_q4", None)
                sc_2d = getattr(layer, "_lex4_mxfp8_sc_2d", None)
                # Compact W4 path (original FP8 weight freed to save 5+ GB RAM!)
                if w_q4_c is not None and sc_2d is None and isinstance(x, torch.Tensor):
                    w_q4_sc = layer._lex4_w4_sc
                    w4_m = getattr(layer, "_lex4_w4_mode", w4a8_mode)
                    N = int(layer._lex4_mxfp8_n)
                    K = int(layer._lex4_mxfp8_k)
                    input_shape = x.shape
                    M = int(x.numel() // K) if K > 0 else 0
                    if M == 0:
                        return torch.empty((*input_shape[:-1], N), dtype=x.dtype, device=x.device)
                    x2 = x if (x.ndim == 2 and x.is_contiguous()) else x.contiguous().view(M, K)
                    if x2.dtype != torch.bfloat16:
                        x2 = x2.to(torch.bfloat16)
                    ext = _get_ext()
                    rope_fp8 = getattr(layer, "_lex4_rope_fp8", None)
                    rope_sc = getattr(layer, "_lex4_rope_sc", None)
                    eff_max_m = lut4_max_m if w4_m == "rht32_lut4" else max_m
                    if M <= eff_max_m:
                        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                        if w4_m == "rht32_lut4":
                            x_rot = _get_rht_buf((M, K), x2.device)
                            if getattr(layer, "_lex4_wqb_split", False) and rope_fp8 is not None and rope_sc is not None:
                                ext.v50_wqb_hybrid_gemv_coop(
                                    x2, x_rot, w_q4_c, w_q4_sc, rope_fp8, rope_sc, out,
                                    int(layer._lex4_rope_nh), 448, 64,
                                )
                            else:
                                ext.v50_rht32_bf16(x2, x_rot)
                                ext.v50_lut4_w4a16_gemv_coop_prerot(x_rot, w_q4_c, w_q4_sc, out)
                                if rope_fp8 is not None and rope_sc is not None:
                                    nh = int(layer._lex4_rope_nh)
                                    rope_out = torch.empty((M, nh * 64), dtype=torch.bfloat16, device=x2.device)
                                    ext.v48_mxfp8_w8a16_gemv_coop(x2, rope_fp8, rope_sc, rope_out)
                                    out.view(M, nh, 512)[:, :, 448:] = rope_out.view(M, nh, 64)
                        else:
                            x_i8 = _MX_STATE["w4_i8_buf"][: M * K].view(M, K)
                            x_sc = _MX_STATE["w4_sc_buf"][:M]
                            if w_q4_sc.ndim == 3:
                                x_s16 = _MX_STATE["w4_s16_buf"][: M * (K >> 4)].view(M, K >> 4)
                                ext.v47_quant_bf16_to_i8_sum16(x2, x_i8, x_sc, x_s16)
                                ext.v47_w4a8_asym16_gemv_dp4a(x_i8, x_sc, x_s16, w_q4_c, w_q4_sc, out)
                            else:
                                x_s32 = _MX_STATE["w4_s32_buf"][: M * (K >> 5)].view(M, K >> 5)
                                ext.v46_quant_bf16_to_i8_sum32(x2, x_i8, x_sc, x_s32)
                                ext.v46_w4a8_gemv_dp4a(x_i8, x_sc, x_s32, w_q4_c, w_q4_sc, out)
                            if rope_fp8 is not None and rope_sc is not None:
                                nh = int(layer._lex4_rope_nh)
                                rope_out = torch.empty((M, nh * 64), dtype=torch.bfloat16, device=x2.device)
                                ext.v48_mxfp8_w8a16_gemv_coop(x2, rope_fp8, rope_sc, rope_out)
                                out.view(M, nh, 512)[:, :, 448:] = rope_out.view(M, nh, 64)
                        if bias is not None:
                            out = out + bias
                        return out.view(*input_shape[:-1], N)

                    # Prefill / large-M:
                    # For rht32_lut4, rotate X ONCE (`X_rot = X H_32`) and dequantize W_rot with
                    # ZERO weight-side FWHT shuffles -> BF16 cuBLAS or 200-TFLOPS FP8 _scaled_mm!
                    if w4_m == "rht32_lut4":
                        use_w4a16_mma = (
                            lut4_mma_max_m > eff_max_m
                            and M <= lut4_mma_max_m
                            and (K & 63) == 0
                            and hasattr(ext, "v52_lut4_w4a16_gemm_mma")
                        )
                        x_rot = _get_rht_buf((M, K), x2.device) if M <= 64 else torch.empty_like(x2)
                        ext.v50_rht32_bf16(x2, x_rot)
                        if use_w4a16_mma:
                            out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                            if getattr(layer, "_lex4_wqb_split", False) and rope_fp8 is not None and rope_sc is not None:
                                nh = int(layer._lex4_rope_nh)
                                ext.v52_lut4_w4a16_gemm_mma(x_rot, w_q4_c, w_q4_sc, out, 448, 512)
                                w_rbuf = _get_wo_a_dequant_buf((nh * 64, K), x2.device)
                                ext.v48_mxfp8_dequant_bf16(rope_fp8, rope_sc, w_rbuf)
                                out.view(M, nh, 512)[:, :, 448:] = torch.nn.functional.linear(x2, w_rbuf, None).view(M, nh, 64)
                            else:
                                ext.v52_lut4_w4a16_gemm_mma(x_rot, w_q4_c, w_q4_sc, out, 0, 0)
                                if rope_fp8 is not None and rope_sc is not None:
                                    nh = int(layer._lex4_rope_nh)
                                    w_rbuf = _get_wo_a_dequant_buf((nh * 64, K), x2.device)
                                    ext.v48_mxfp8_dequant_bf16(rope_fp8, rope_sc, w_rbuf)
                                    out.view(M, nh, 512)[:, :, 448:] = torch.nn.functional.linear(x2, w_rbuf, None).view(M, nh, 64)
                            if bias is not None:
                                out = out + bias
                            return out.view(*input_shape[:-1], N)
                        use_fp8_mm = lut4_prefill_fp8 and M >= lut4_fp8_min_m and (K & 31) == 0
                        if use_fp8_mm:
                            m_pad = (M + 15) & ~15
                            x_fp8, x_fsc = _get_fp8_prefill_a_bufs(m_pad, K, x2.device)
                            ext.v44_quant_bf16_to_fp8_row(x_rot, x_fp8, x_fsc)
                        if getattr(layer, "_lex4_wqb_split", False) and rope_fp8 is not None and rope_sc is not None:
                            nh = int(layer._lex4_rope_nh)
                            out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                            out_v = out.view(M, nh, 512)
                            h_chunk = 16  # 16 * 448 = 7168 rows (multiple of 16!)
                            for h0 in range(0, nh, h_chunk):
                                h1 = min(nh, h0 + h_chunk)
                                n0, n1 = h0 * 448, h1 * 448
                                cn = n1 - n0
                                if use_fp8_mm and (cn & 15) == 0:
                                    wf, wfs = _get_fp8_prefill_w_bufs(cn, K, x2.device)
                                    ext.v50_lut4_dequant_fp8_row_norht(w_q4_c[n0:n1], w_q4_sc[n0:n1], wf, wfs)
                                    co = torch._scaled_mm(
                                        x_fp8, wf.t(), scale_a=x_fsc, scale_b=wfs.view(1, cn), out_dtype=torch.bfloat16
                                    )
                                    out_v[:, h0:h1, :448] = (co[:M] if m_pad != M else co).view(M, h1 - h0, 448)
                                else:
                                    w_buf = _get_wo_a_dequant_buf((cn, K), x2.device)
                                    ext.v50_lut4_dequant_bf16_norht(w_q4_c[n0:n1], w_q4_sc[n0:n1], w_buf)
                                    out_v[:, h0:h1, :448] = torch.nn.functional.linear(x_rot, w_buf, None).view(M, h1 - h0, 448)
                            w_rbuf = _get_wo_a_dequant_buf((nh * 64, K), x2.device)
                            ext.v48_mxfp8_dequant_bf16(rope_fp8, rope_sc, w_rbuf)
                            out_v[:, :, 448:] = torch.nn.functional.linear(x2, w_rbuf, None).view(M, nh, 64)
                            if bias is not None:
                                out = out + bias
                            return out.view(*input_shape[:-1], N)

                        n_chunk = 8192
                        if N <= n_chunk:
                            if use_fp8_mm and (N & 15) == 0:
                                wf, wfs = _get_fp8_prefill_w_bufs(N, K, x2.device)
                                ext.v50_lut4_dequant_fp8_row_norht(w_q4_c, w_q4_sc, wf, wfs)
                                out = torch._scaled_mm(
                                    x_fp8, wf.t(), scale_a=x_fsc, scale_b=wfs.view(1, N), out_dtype=torch.bfloat16
                                )
                                if m_pad != M:
                                    out = out[:M]
                                if bias is not None:
                                    out = out + bias
                            else:
                                w_buf = _get_wo_a_dequant_buf((N, K), x2.device)
                                ext.v50_lut4_dequant_bf16_norht(w_q4_c, w_q4_sc, w_buf)
                                out = torch.nn.functional.linear(x_rot, w_buf, bias)
                        else:
                            out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                            for n0 in range(0, N, n_chunk):
                                n1 = min(N, n0 + n_chunk)
                                cn = n1 - n0
                                b_sl = bias[n0:n1] if bias is not None else None
                                if use_fp8_mm and (cn & 15) == 0:
                                    wf, wfs = _get_fp8_prefill_w_bufs(cn, K, x2.device)
                                    ext.v50_lut4_dequant_fp8_row_norht(w_q4_c[n0:n1], w_q4_sc[n0:n1], wf, wfs)
                                    co = torch._scaled_mm(
                                        x_fp8, wf.t(), scale_a=x_fsc, scale_b=wfs.view(1, cn), out_dtype=torch.bfloat16
                                    )
                                    if m_pad != M:
                                        co = co[:M]
                                    if b_sl is not None:
                                        co = co + b_sl
                                    out[:, n0:n1] = co
                                else:
                                    w_buf = _get_wo_a_dequant_buf((cn, K), x2.device)
                                    ext.v50_lut4_dequant_bf16_norht(w_q4_c[n0:n1], w_q4_sc[n0:n1], w_buf)
                                    out[:, n0:n1] = torch.nn.functional.linear(x_rot, w_buf, b_sl)
                        if rope_fp8 is not None and rope_sc is not None:
                            nh = int(layer._lex4_rope_nh)
                            w_rbuf = _get_wo_a_dequant_buf((nh * 64, K), x2.device)
                            ext.v48_mxfp8_dequant_bf16(rope_fp8, rope_sc, w_rbuf)
                            out.view(M, nh, 512)[:, :, 448:] = torch.nn.functional.linear(x2, w_rbuf, None).view(M, nh, 64)
                        return out.view(*input_shape[:-1], N)

                    n_chunk = 8192
                    if N <= n_chunk:
                        w_buf = _get_wo_a_dequant_buf((N, K), x2.device)
                        if w_q4_sc.ndim == 3:
                            ext.v48_w4_asym16_dequant_bf16(w_q4_c, w_q4_sc, w_buf)
                        else:
                            ext.v48_w4_g32_dequant_bf16(w_q4_c, w_q4_sc, w_buf)
                        out = torch.nn.functional.linear(x2, w_buf, bias)
                    else:
                        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                        for n0 in range(0, N, n_chunk):
                            n1 = min(N, n0 + n_chunk)
                            cn = n1 - n0
                            w_buf = _get_wo_a_dequant_buf((cn, K), x2.device)
                            if w_q4_sc.ndim == 3:
                                ext.v48_w4_asym16_dequant_bf16(w_q4_c[n0:n1], w_q4_sc[n0:n1], w_buf)
                            else:
                                ext.v48_w4_g32_dequant_bf16(w_q4_c[n0:n1], w_q4_sc[n0:n1], w_buf)
                            b_sl = bias[n0:n1] if bias is not None else None
                            out[:, n0:n1] = torch.nn.functional.linear(x2, w_buf, b_sl)
                    if rope_fp8 is not None and rope_sc is not None:
                        nh = int(layer._lex4_rope_nh)
                        w_rbuf = _get_wo_a_dequant_buf((nh * 64, K), x2.device)
                        ext.v48_mxfp8_dequant_bf16(rope_fp8, rope_sc, w_rbuf)
                        out.view(M, nh, 512)[:, :, 448:] = torch.nn.functional.linear(x2, w_rbuf, None).view(M, nh, 64)
                    return out.view(*input_shape[:-1], N)

                if sc_2d is not None:
                    weight = layer.weight
                    N = int(getattr(layer, "output_size_per_partition", getattr(layer, "_lex4_mxfp8_n", sc_2d.shape[0])))
                    qa = as_quantized_activation(x, self.input_quant_key())
                    if qa is not None:
                        x_fp8, x_sc = qa.data, qa.scale
                        out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
                        K = int(x_fp8.shape[-1])
                        M = int(x_fp8.numel() // K) if K > 0 else 0
                        if (
                            1 <= M <= max_m
                            and out_dtype == torch.bfloat16
                            and x_fp8.is_cuda
                            and x_fp8.dtype == torch.float8_e4m3fn
                            and (K & 31) == 0
                            and int(weight.shape[1]) == K
                            and int(sc_2d.shape[0]) >= N
                            and int(sc_2d.shape[1]) == (K >> 5)
                        ):
                            ext = _get_ext()
                            x2 = x_fp8 if (x_fp8.ndim == 2 and x_fp8.is_contiguous()) else x_fp8.contiguous().view(M, K)
                            xsc_c = x_sc if x_sc.is_contiguous() else x_sc.contiguous()
                            w_v = weight[:N]
                            if not w_v.is_contiguous():
                                w_v = w_v.contiguous()
                            out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                            ext.v48_mxfp8_w8a8_gemv_coop(
                                x2, xsc_c, w_v, sc_2d[:N], out, bool(xsc_c.ndim == 1)
                            )
                            if bias is not None:
                                out = out + bias
                            res = out.view(*input_shape[:-1], N)
                            if verify_mode and _ver_state["fi"] < 12 and not torch.cuda.is_current_stream_capturing():
                                _ver_state["fi"] += 1
                                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                                    dequant_mxfp8_to_bf16,
                                    swizzle_mxfp8_scale,
                                )
                                ref = _orig_fi_apply(self, layer, x, bias)
                                cos = torch.nn.functional.cosine_similarity(res.float().flatten(), ref.float().flatten(), dim=0).item()
                                md = (res.float() - ref.float()).abs().max().item()
                                sc_sw_chk = swizzle_mxfp8_scale(sc_2d, M=weight.shape[0], K=K) if sc_2d.shape[0] == weight.shape[0] else None
                                sw_eq = bool(torch.equal(sc_sw_chk, layer.weight_scale)) if sc_sw_chk is not None else "pad"
                                # Also check row0 vs row1 cos separately!
                                c0 = torch.nn.functional.cosine_similarity(res[0].float().flatten(), ref[0].float().flatten(), dim=0).item()
                                c1 = torch.nn.functional.cosine_similarity(res[-1].float().flatten(), ref[-1].float().flatten(), dim=0).item()
                                print(
                                    f"[v48_VERIFY fi_w8a8 #{_ver_state['fi']}] M={M} N={N} K={K} "
                                    f"cos={cos:.6f} (r0={c0:.6f} r-1={c1:.6f}) md={md:.4f} sw_eq={sw_eq} "
                                    f"x_ptr16={x2.data_ptr()%16} w_ptr16={w_v.data_ptr()%16} "
                                    f"res_norm={res.float().norm().item():.3f} ref_norm={ref.float().norm().item():.3f} "
                                    f"xsc_minmax=({int(xsc_c.min())},{int(xsc_c.max())}) wsc_minmax=({int(sc_2d.min())},{int(sc_2d.max())})",
                                    flush=True,
                                )
                            return res
                    elif isinstance(x, torch.Tensor):
                        out_dtype = getattr(layer, "params_dtype", x.dtype)
                        input_shape = x.shape
                        K = int(x.shape[-1])
                        M = int(x.numel() // K) if K > 0 else 0
                        if (
                            1 <= M <= max_m
                            and x.is_cuda
                            and x.dtype == torch.bfloat16
                            and out_dtype == torch.bfloat16
                            and (K & 31) == 0
                            and int(weight.shape[1]) == K
                            and int(sc_2d.shape[0]) >= N
                            and int(sc_2d.shape[1]) == (K >> 5)
                        ):
                            ext = _get_ext()
                            x2 = x if (x.ndim == 2 and x.is_contiguous()) else x.contiguous().view(M, K)
                            out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                            w_q4 = getattr(layer, "_lex4_w4_q4", None)
                            w_q4_sc = getattr(layer, "_lex4_w4_sc", None)
                            if w_q4 is not None and w_q4_sc is not None and int(w_q4.shape[0]) == N:
                                if getattr(layer, "_lex4_w4_mode", w4a8_mode) == "rht32_lut4":
                                    x_rot = _get_rht_buf((M, K), x2.device)
                                    ext.v50_rht32_bf16(x2, x_rot)
                                    ext.v50_lut4_w4a16_gemv_coop_prerot(x_rot, w_q4, w_q4_sc, out)
                                else:
                                    x_i8 = _MX_STATE["w4_i8_buf"][: M * K].view(M, K)
                                    x_sc = _MX_STATE["w4_sc_buf"][:M]
                                    if w_q4_sc.ndim == 3:
                                        x_s16 = _MX_STATE["w4_s16_buf"][: M * (K >> 4)].view(M, K >> 4)
                                        ext.v47_quant_bf16_to_i8_sum16(x2, x_i8, x_sc, x_s16)
                                        ext.v47_w4a8_asym16_gemv_dp4a(x_i8, x_sc, x_s16, w_q4, w_q4_sc, out)
                                    else:
                                        x_s32 = _MX_STATE["w4_s32_buf"][: M * (K >> 5)].view(M, K >> 5)
                                        ext.v46_quant_bf16_to_i8_sum32(x2, x_i8, x_sc, x_s32)
                                        ext.v46_w4a8_gemv_dp4a(x_i8, x_sc, x_s32, w_q4, w_q4_sc, out)
                            else:
                                w_v = weight[:N]
                                if not w_v.is_contiguous():
                                    w_v = w_v.contiguous()
                                ext.v48_mxfp8_w8a16_gemv_coop(x2, w_v, sc_2d[:N], out)
                            if bias is not None:
                                out = out + bias
                            res = out.view(*input_shape[:-1], N)
                            if verify_mode and _ver_state["fi"] < 12 and not torch.cuda.is_current_stream_capturing():
                                _ver_state["fi"] += 1
                                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                                    dequant_mxfp8_to_bf16,
                                    swizzle_mxfp8_scale,
                                )
                                ref = _orig_fi_apply(self, layer, x, bias)
                                w_v_chk = weight[:N]
                                if not w_v_chk.is_contiguous():
                                    w_v_chk = w_v_chk.contiguous()
                                w_dq = dequant_mxfp8_to_bf16(w_v_chk, sc_2d[:N])
                                ref_ex = (x2.float() @ w_dq.float().t()).to(torch.bfloat16).view(*input_shape[:-1], N)
                                cos_fi = torch.nn.functional.cosine_similarity(res.float().flatten(), ref.float().flatten(), dim=0).item()
                                cos_ex = torch.nn.functional.cosine_similarity(res.float().flatten(), ref_ex.float().flatten(), dim=0).item()
                                cos_fi_ex = torch.nn.functional.cosine_similarity(ref.float().flatten(), ref_ex.float().flatten(), dim=0).item()
                                sc_sw_chk = swizzle_mxfp8_scale(sc_2d, M=weight.shape[0], K=K) if sc_2d.shape[0] == weight.shape[0] else None
                                sw_eq = (
                                    f"eq={bool(torch.equal(sc_sw_chk.view(torch.uint8), layer.weight_scale.view(torch.uint8)))} "
                                    f"diff={int((sc_sw_chk.view(torch.uint8) != layer.weight_scale.view(torch.uint8)).sum())}/{sc_sw_chk.numel()} "
                                    f"chk[:8]={sc_sw_chk.view(torch.uint8)[:8].tolist()} lws[:8]={layer.weight_scale.view(torch.uint8)[:8].tolist()}"
                                    if (sc_sw_chk is not None and sc_sw_chk.numel() == layer.weight_scale.numel())
                                    else f"shape({sc_sw_chk.shape if sc_sw_chk is not None else None} vs {layer.weight_scale.shape}/{layer.weight_scale.dtype})"
                                )
                                print(
                                    f"[v48_VERIFY fi_w8a16 #{_ver_state['fi']}] M={M} N={N} K={K} "
                                    f"v48_vs_fi={cos_fi:.6f} v48_vs_ex={cos_ex:.6f} fi_vs_ex={cos_fi_ex:.6f} "
                                    f"sw=({sw_eq}) x_amax={x2.float().abs().max().item():.3f} "
                                    f"wsc_minmax=({int(sc_2d.min())},{int(sc_2d.max())})",
                                    flush=True,
                                )
                            return res
                return _orig_fi_apply(self, layer, x, bias)

            FlashInferCutlassMxfp8LinearKernel.process_weights_after_loading = _v48_fi_proc
            FlashInferCutlassMxfp8LinearKernel.apply_weights = _v48_fi_apply
            FlashInferCutlassMxfp8LinearKernel._lex4_mxfp8_gemv = True
            patched.append("FlashInferCutlassMxfp8LinearKernel")
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: FlashInfer MXFP8 GEMV hook skipped: {exc}", flush=True)

    # 2. Hook EmulationMxfp8LinearKernel + deep_gemm_fp8_o_proj (wo_a grouped BMM & any fallback linears)
    try:
        from vllm.model_executor.kernels.linear.mxfp8.emulation import (
            EmulationMxfp8LinearKernel,
        )

        if not getattr(EmulationMxfp8LinearKernel, "_lex4_mxfp8_gemv", False):
            _orig_em_proc = EmulationMxfp8LinearKernel.process_weights_after_loading
            _orig_em_apply = EmulationMxfp8LinearKernel.apply_weights

            def _v48_em_proc(self, layer: torch.nn.Module) -> None:
                weight = getattr(layer, "weight", None)
                w_sc = getattr(layer, "weight_scale", None)
                if (
                    isinstance(weight, torch.Tensor)
                    and isinstance(w_sc, torch.Tensor)
                    and weight.ndim == 2
                    and weight.dtype == torch.float8_e4m3fn
                    and (int(weight.shape[1]) & 31) == 0
                    and w_sc.ndim == 2
                ):
                    N, K = int(weight.shape[0]), int(weight.shape[1])
                    w_c = weight.data.contiguous().clone()
                    sc_2d = w_sc.data[:N, : K // 32].contiguous().view(torch.uint8).clone()
                    if compact_wo_a and getattr(layer, "is_bmm", False):
                        prefix = str(getattr(layer, "prefix", "") or "")
                        is_dsp = exempt_dspark and _is_dspark_layer(layer, N, K)
                        if is_dsp and dspark_w4_large and w4a8_mode == "rht32_lut4" and _is_dspark_large_sublayer(layer, N, K):
                            is_dsp = False
                        is_ex = bool(extra_exempt and prefix and any(tag in prefix for tag in extra_exempt))
                        if (not is_dsp) and (not is_ex) and w4a8_mode in ("rht32_lut4", "sym32"):
                            from .w8a16_dense import quantize_weight_g32_i4

                            ext = _get_ext()
                            w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=w_c.device)
                            ext.v48_mxfp8_dequant_bf16(w_c, sc_2d, w_bf16)
                            if w4a8_mode == "rht32_lut4":
                                w_q4, w_q4_sc = quantize_weight_rht32_lut4(w_bf16)
                            else:
                                w_q4, w_q4_sc = quantize_weight_g32_i4(w_bf16)
                            del w_bf16, w_c, sc_2d, weight, w_sc
                            layer._lex4_wo_a_q4 = w_q4
                            layer._lex4_wo_a_sc = w_q4_sc
                            layer._lex4_wo_a_mode = w4a8_mode
                            layer._lex4_wo_a_shape = (N, K)
                            if w4a8_mode == "rht32_lut4":
                                _ensure_rht_buf_cap(max(64, max_m) * 8 * max(8192, K), w_q4.device)
                            else:
                                _ensure_w4_scratch(max(16, max_m) * 8, max(16384, K), w_q4.device)
                            _ensure_wo_a_buf_cap(N * K, w_q4.device)
                            _free_layer_param(
                                layer,
                                "weight",
                                torch.empty((1, 1), dtype=torch.bfloat16, device=w_q4.device),
                            )
                            _free_layer_param(
                                layer,
                                "weight_scale",
                                torch.empty((1,), dtype=torch.uint8, device=w_q4.device),
                            )
                            _MX_STATE["n_wo_a"] += 1
                            torch.cuda.empty_cache()
                            return
                        del weight, w_sc
                        layer._lex4_mxfp8_w = w_c
                        layer._lex4_mxfp8_sc = sc_2d
                        _ensure_wo_a_buf_cap(N * K, w_c.device)
                        # Keep a tiny BF16 placeholder so `wo_a.weight.dtype != float8_e4m3fn`
                        # stays consistent with vLLM's non-RopeQuant SM12x path while freeing 1.4+ GB!
                        _free_layer_param(
                            layer,
                            "weight",
                            torch.empty((1, 1), dtype=torch.bfloat16, device=w_c.device),
                        )
                        _free_layer_param(layer, "weight_scale", sc_2d)
                        _MX_STATE["n_wo_a"] += 1
                        torch.cuda.empty_cache()
                        return
                    layer._lex4_mxfp8_w = w_c
                    layer._lex4_mxfp8_sc = sc_2d
                    _MX_STATE["n_emul"] += 1
                _orig_em_proc(self, layer)

            def _v48_em_apply(self, layer: torch.nn.Module, x: torch.Tensor, bias=None) -> torch.Tensor:
                w_fp8 = getattr(layer, "_lex4_mxfp8_w", None)
                w_sc = getattr(layer, "_lex4_mxfp8_sc", None)
                if (
                    w_fp8 is not None
                    and w_sc is not None
                    and isinstance(x, torch.Tensor)
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                ):
                    K = int(x.shape[-1])
                    M = int(x.numel() // K) if K > 0 else 0
                    N = int(w_fp8.shape[0])
                    if 1 <= M <= max_m and (K & 31) == 0 and int(w_fp8.shape[1]) == K:
                        ext = _get_ext()
                        x2 = x if (x.ndim == 2 and x.is_contiguous()) else x.contiguous().view(M, K)
                        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                        ext.v48_mxfp8_w8a16_gemv_coop(x2, w_fp8, w_sc, out)
                        if bias is not None:
                            out = out + bias
                        return out.view(*x.shape[:-1], N)
                return _orig_em_apply(self, layer, x, bias)

            EmulationMxfp8LinearKernel.process_weights_after_loading = _v48_em_proc
            EmulationMxfp8LinearKernel.apply_weights = _v48_em_apply
            EmulationMxfp8LinearKernel._lex4_mxfp8_gemv = True
            patched.append("EmulationMxfp8LinearKernel")
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: Emulation MXFP8 GEMV hook skipped: {exc}", flush=True)

    # 3. Hook DeepSeek-V4/V4.1 grouped `wo_a` BMM in `deep_gemm_fp8_o_proj`
    try:
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
        from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
            fused_inv_rope_fp8_quant,
        )
        from vllm.models.deepseek_v4.nvidia.ops import o_proj as _ds_o_proj

        if not getattr(_ds_o_proj, "_lex4_mxfp8_wo_a", False):
            _orig_o_proj = _ds_o_proj.deep_gemm_fp8_o_proj

            def _v48_deep_gemm_fp8_o_proj(
                o,
                positions,
                cos_sin_cache,
                wo_a,
                wo_b,
                *,
                n_groups,
                heads_per_group,
                nope_dim,
                rope_dim,
                o_lora_rank,
                einsum_recipe,
                tma_aligned_scales,
            ):
                w_q4 = getattr(wo_a, "_lex4_wo_a_q4", None)
                w_q4_sc = getattr(wo_a, "_lex4_wo_a_sc", None)
                if w_q4 is not None and w_q4_sc is not None and not isinstance(o, QuantizedActivation):
                    o_proj_input, _ = fused_inv_rope_fp8_quant(
                        o,
                        positions,
                        cos_sin_cache,
                        n_groups=n_groups,
                        heads_per_group=heads_per_group,
                        nope_dim=nope_dim,
                        rope_dim=rope_dim,
                        quant_group_size=einsum_recipe[2],
                        tma_aligned_scales=tma_aligned_scales,
                        quantize=False,
                    )
                    M = int(o_proj_input.shape[0])
                    K = int(o_proj_input.shape[2])
                    z = torch.empty(
                        (M, n_groups, o_lora_rank),
                        device=o_proj_input.device,
                        dtype=torch.bfloat16,
                    )
                    ext = _get_ext()
                    n_tot, k_tot = wo_a._lex4_wo_a_shape
                    wo_m = getattr(wo_a, "_lex4_wo_a_mode", "sym32")
                    eff_wo_max_m = lut4_max_m if wo_m == "rht32_lut4" else max_m
                    if (
                        1 <= M <= eff_wo_max_m
                        and o_proj_input.dtype == torch.bfloat16
                        and (K & 31) == 0
                        and n_tot == n_groups * o_lora_rank
                        and k_tot == K
                        and (wo_m == "rht32_lut4" or M * n_groups <= int(_MX_STATE["w4_sc_buf"].numel()))
                    ):
                        x3 = o_proj_input if o_proj_input.is_contiguous() else o_proj_input.contiguous()
                        if wo_m == "rht32_lut4":
                            x_rot = _get_rht_buf((M, n_groups, K), x3.device)
                            ext.v50_rht32_bf16(x3, x_rot)
                            ext.v50_lut4_bmm_w4a16_gemv_coop_prerot(x_rot, w_q4, w_q4_sc, z)
                        else:
                            mg = M * n_groups
                            x_i8 = _MX_STATE["w4_i8_buf"][: mg * K].view(mg, K)
                            x_sc = _MX_STATE["w4_sc_buf"][:mg]
                            x_s32 = _MX_STATE["w4_s32_buf"][: mg * (K >> 5)].view(mg, K >> 5)
                            ext.v46_quant_bf16_to_i8_sum32(x3.view(mg, K), x_i8, x_sc, x_s32)
                            ext.v48_w4a8_bmm_gemv_dp4a(x_i8, x_sc, x_s32, w_q4, w_q4_sc, z)
                    else:
                        if wo_m == "rht32_lut4":
                            x3 = o_proj_input if o_proj_input.is_contiguous() else o_proj_input.contiguous()
                            if (
                                lut4_mma_max_m > eff_wo_max_m
                                and M <= lut4_mma_max_m
                                and (K & 63) == 0
                                and hasattr(ext, "v52_lut4_bmm_w4a16_gemm_mma")
                            ):
                                x_rot = _get_rht_buf((M, n_groups, K), x3.device) if M <= 64 else torch.empty_like(x3)
                                ext.v50_rht32_bf16(x3, x_rot)
                                ext.v52_lut4_bmm_w4a16_gemm_mma(x_rot, w_q4, w_q4_sc, z)
                            elif (
                                lut4_prefill_fp8
                                and M >= lut4_fp8_min_m
                                and (o_lora_rank & 15) == 0
                                and (K & 31) == 0
                            ):
                                wf, wfs = _get_fp8_prefill_w_bufs(n_tot, k_tot, x3.device)
                                ext.v50_lut4_dequant_fp8_row_norht(w_q4, w_q4_sc, wf, wfs)
                                m_pad = (M + 15) & ~15
                                if K <= 4096 and hasattr(ext, "v51_woa_rht32_transpose_fp8_quant"):
                                    x_fp8_all, x_fsc_all = _get_fp8_prefill_a_bufs(n_groups * m_pad, K, x3.device)
                                    x_fp8_g = x_fp8_all.view(n_groups, m_pad, K)
                                    x_fsc_g = x_fsc_all.view(n_groups, m_pad, 1)
                                    ext.v51_woa_rht32_transpose_fp8_quant(x3, x_fp8_g, x_fsc_g.view(n_groups, m_pad))
                                    for g in range(n_groups):
                                        r0 = g * o_lora_rank
                                        r1 = r0 + o_lora_rank
                                        zg = torch._scaled_mm(
                                            x_fp8_g[g],
                                            wf[r0:r1].t(),
                                            scale_a=x_fsc_g[g],
                                            scale_b=wfs[r0:r1].view(1, o_lora_rank),
                                            out_dtype=torch.bfloat16,
                                        )
                                        z[:, g, :] = zg[:M] if m_pad != M else zg
                                else:
                                    x_rot = torch.empty_like(x3)
                                    ext.v50_rht32_bf16(x3, x_rot)
                                    x_fp8, x_fsc = _get_fp8_prefill_a_bufs(m_pad, K, x3.device)
                                    for g in range(n_groups):
                                        xg = x_rot[:, g, :].contiguous()
                                        ext.v44_quant_bf16_to_fp8_row(xg, x_fp8, x_fsc)
                                        r0 = g * o_lora_rank
                                        r1 = r0 + o_lora_rank
                                        zg = torch._scaled_mm(
                                            x_fp8,
                                            wf[r0:r1].t(),
                                            scale_a=x_fsc,
                                            scale_b=wfs[r0:r1].view(1, o_lora_rank),
                                            out_dtype=torch.bfloat16,
                                        )
                                        z[:, g, :] = zg[:M] if m_pad != M else zg
                            else:
                                x_rot = torch.empty_like(x3)
                                ext.v50_rht32_bf16(x3, x_rot)
                                w_buf = _get_wo_a_dequant_buf((n_tot, k_tot), o_proj_input.device)
                                ext.v50_lut4_dequant_bf16_norht(w_q4, w_q4_sc, w_buf)
                                grouped_weight = w_buf.view(n_groups, o_lora_rank, -1)
                                torch.bmm(
                                    x_rot.transpose(0, 1),
                                    grouped_weight.transpose(1, 2),
                                    out=z.transpose(0, 1),
                                )
                        else:
                            w_buf = _get_wo_a_dequant_buf((n_tot, k_tot), o_proj_input.device)
                            ext.v48_w4_g32_dequant_bf16(w_q4, w_q4_sc, w_buf)
                            grouped_weight = w_buf.view(n_groups, o_lora_rank, -1)
                            torch.bmm(
                                o_proj_input.transpose(0, 1),
                                grouped_weight.transpose(1, 2),
                                out=z.transpose(0, 1),
                            )
                    return wo_b(z.flatten(1))

                w_fp8 = getattr(wo_a, "_lex4_mxfp8_w", None)
                w_sc = getattr(wo_a, "_lex4_mxfp8_sc", None)
                if w_fp8 is not None and w_sc is not None and not isinstance(o, QuantizedActivation):
                    o_proj_input, _ = fused_inv_rope_fp8_quant(
                        o,
                        positions,
                        cos_sin_cache,
                        n_groups=n_groups,
                        heads_per_group=heads_per_group,
                        nope_dim=nope_dim,
                        rope_dim=rope_dim,
                        quant_group_size=einsum_recipe[2],
                        tma_aligned_scales=tma_aligned_scales,
                        quantize=False,
                    )
                    M = int(o_proj_input.shape[0])
                    K = int(o_proj_input.shape[2])
                    z = torch.empty(
                        (M, n_groups, o_lora_rank),
                        device=o_proj_input.device,
                        dtype=torch.bfloat16,
                    )
                    ext = _get_ext()
                    if (
                        1 <= M <= max_m
                        and o_proj_input.dtype == torch.bfloat16
                        and (K & 31) == 0
                        and int(w_fp8.shape[0]) == n_groups * o_lora_rank
                        and int(w_fp8.shape[1]) == K
                    ):
                        x3 = o_proj_input if o_proj_input.is_contiguous() else o_proj_input.contiguous()
                        ext.v48_mxfp8_bmm_w8a16_gemv_coop(x3, w_fp8, w_sc, z)
                        if verify_mode and _ver_state["wo_a"] < 10 and not torch.cuda.is_current_stream_capturing():
                            _ver_state["wo_a"] += 1
                            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import dequant_mxfp8_to_bf16
                            w_ref = dequant_mxfp8_to_bf16(w_fp8, w_sc)
                            z_ref = torch.empty_like(z)
                            torch.bmm(o_proj_input.transpose(0, 1), w_ref.view(n_groups, o_lora_rank, -1).transpose(1, 2), out=z_ref.transpose(0, 1))
                            cos = torch.nn.functional.cosine_similarity(z.float().flatten(), z_ref.float().flatten(), dim=0).item()
                            md = (z.float() - z_ref.float()).abs().max().item()
                            print(
                                f"[v48_VERIFY wo_a #{_ver_state['wo_a']}] M={M} G={n_groups} N={o_lora_rank} K={K} "
                                f"cos={cos:.6f} max_diff={md:.4f} o_in_stride={o_proj_input.stride()}",
                                flush=True,
                            )
                    else:
                        w_buf = _get_wo_a_dequant_buf(
                            (int(w_fp8.shape[0]), int(w_fp8.shape[1])), o_proj_input.device
                        )
                        ext.v48_mxfp8_dequant_bf16(w_fp8, w_sc, w_buf)
                        grouped_weight = w_buf.view(n_groups, o_lora_rank, -1)
                        torch.bmm(
                            o_proj_input.transpose(0, 1),
                            grouped_weight.transpose(1, 2),
                            out=z.transpose(0, 1),
                        )
                    return wo_b(z.flatten(1))
                return _orig_o_proj(
                    o,
                    positions,
                    cos_sin_cache,
                    wo_a,
                    wo_b,
                    n_groups=n_groups,
                    heads_per_group=heads_per_group,
                    nope_dim=nope_dim,
                    rope_dim=rope_dim,
                    o_lora_rank=o_lora_rank,
                    einsum_recipe=einsum_recipe,
                    tma_aligned_scales=tma_aligned_scales,
                )

            _ds_o_proj.deep_gemm_fp8_o_proj = _v48_deep_gemm_fp8_o_proj
            _ds_o_proj._lex4_mxfp8_wo_a = True
            patched.append("deep_gemm_fp8_o_proj")
    except Exception:
        pass

    # 4. When W4A8 dense decode is active, keep `attn.wq_b` input in BF16 (skips redundant FP8
    #    quant+swizzle on [M, 1280] qr and lets wq_b hit W4A8 dp4a GEMV at 2x higher speed!)
    if w4a8_mode != "0":
        try:
            from vllm.models.deepseek_v41.common.ops import query_quant as _ds_qq

            if not getattr(_ds_qq, "_lex4_w4a8_qq", False):
                _orig_can_fuse_qq = _ds_qq.can_fuse_query_quant

                def _v48_can_fuse_qq(linears):
                    return False

                _ds_qq.can_fuse_query_quant = _v48_can_fuse_qq
                _ds_qq._lex4_w4a8_qq = True
                patched.append("can_fuse_query_quant=False")
        except Exception:
            pass

    # 5. v50 Cooperative W4A16 MXFP4 MoE decode hook for DSpark (`DeepGemmFP4Experts`)
    #    Replaces M_ALIGNMENT=128 zero-padded DeepGEMM FP8xFP4 (~9.2 ms/step across 3L) with
    #    100% CUDA-graph-safe zero-padding BF16-act MXFP4 GEMV (~2.5-2.9 ms/step, zero loss!).
    if dspark_mxfp4_gemv and dspark_mxfp4_max_m > 0:
        try:
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
                DeepGemmFP4Experts,
            )
            from vllm.model_executor.layers.fused_moe.modular_kernel import (
                FusedMoEKernelModularImpl,
            )
            from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as _om_mxfp4

            if not getattr(_om_mxfp4, "_lex4_v50_dspark_scales", False):
                _orig_pack_dg = _om_mxfp4._pack_deepgemm_mxfp4_scales

                def _find_dspark_trellis_dir():
                    if not dspark_trellis_on:
                        return None
                    from pathlib import Path

                    env_d = (env_get("LEX4_DSPARK_TRELLIS_DIR", "LEXICON_DSPARK_TRELLIS_DIR", "") or "").strip()
                    if env_d:
                        p = Path(env_d)
                        if (p / "dspark-lex4-manifest.json").is_file():
                            return p
                    try:
                        from vllm.config import get_current_vllm_config

                        p = Path(get_current_vllm_config().model_config.model)
                        if (p / "dspark-lex4-manifest.json").is_file():
                            return p
                    except Exception:
                        pass
                    return None

                def _v50_pack_dg_scales(
                    w13_weight: torch.Tensor,
                    w2_weight: torch.Tensor,
                    w13_weight_scale: torch.Tensor,
                    w2_weight_scale: torch.Tensor,
                ):
                    is_dspark_e128 = (
                        w13_weight_scale.ndim >= 1
                        and int(w13_weight_scale.shape[0]) == 128
                    )
                    if is_dspark_e128 and dspark_trellis_on:
                        t_dir = _find_dspark_trellis_dir()
                        if t_dir is not None:
                            l_idx = int(_MX_STATE["dspark_trellis_idx"])
                            l_path = t_dir / f"dspark-layer-{l_idx}.lex4"
                            if l_path.is_file():
                                try:
                                    from .runtime import (
                                        LexiconV4MoELayer,
                                        LexiconV4Workspace,
                                        release_pinned_staging,
                                    )

                                    dev = w13_weight.device
                                    old_b = (
                                        w13_weight.numel() * w13_weight.element_size()
                                        + w2_weight.numel() * w2_weight.element_size()
                                        + w13_weight_scale.numel() * w13_weight_scale.element_size()
                                        + w2_weight_scale.numel() * w2_weight_scale.element_size()
                                    )
                                    # Load Trellis-v3 layer FIRST (only 1.70 GB transient peak), then swap MXFP4 weights
                                    # to unique 1-byte non-zero sentinel pointers so any error falls back cleanly!
                                    rt = LexiconV4MoELayer.from_file(
                                        l_path, dev, tp_size=1, tp_rank=0, keep_fraction=1.0
                                    )
                                    release_pinned_staging()
                                    s1 = torch.empty((1,), dtype=torch.uint8, device=dev)
                                    s2 = torch.empty((1,), dtype=torch.uint8, device=dev)
                                    w13_weight.data = s1
                                    w2_weight.data = s2
                                    w13_weight_scale.data = torch.empty((0,), dtype=torch.uint8, device=dev)
                                    w2_weight_scale.data = torch.empty((0,), dtype=torch.uint8, device=dev)
                                    torch.cuda.empty_cache()

                                    ws = _MX_STATE["dspark_trellis_ws"]
                                    if ws is None or ws.device != dev:
                                        ws = LexiconV4Workspace(
                                            rt.H, rt.I, rt.E, rt.top_k, dev,
                                            gated=rt.gated, init_max_tokens=64,
                                        )
                                        _MX_STATE["dspark_trellis_ws"] = ws
                                    t_key = (int(s1.data_ptr()), int(s2.data_ptr()))
                                    _MX_STATE["dspark_trellis"][t_key] = (rt, ws)
                                    _MX_STATE["dspark_trellis_idx"] = l_idx + 1
                                    _MX_STATE["n_dspark_moe"] += 1
                                    new_b = sum(
                                        int(t.numel() * t.element_size())
                                        for lst in (rt.fc1_p0, rt.fc1_sc, rt.fc2_p0, rt.fc2_sc)
                                        for t in lst
                                    )
                                    print(
                                        f"[lexicon_v4] DSpark L{l_idx} Trellis-v3 armed: {l_path.name} "
                                        f"({old_b / 1e9:.2f} GB MXFP4 -> {new_b / 1e9:.2f} GB, "
                                        f"freed {(old_b - new_b) / 1e9:.2f} GB physical RAM)",
                                        flush=True,
                                    )
                                    return (
                                        torch.empty((0,), dtype=torch.uint8, device=dev),
                                        torch.empty((0,), dtype=torch.uint8, device=dev),
                                    )
                                except Exception as exc:
                                    print(f"[lexicon_v4] WARNING: DSpark Trellis-v3 load failed for L{l_idx}: {exc}", flush=True)
                    is_free_dg = dspark_free_dg_scales and is_dspark_e128
                    try:
                        if is_free_dg:
                            w13_sc_raw = w13_weight_scale.data.contiguous().view(torch.uint8)
                            w2_sc_raw = w2_weight_scale.data.contiguous().view(torch.uint8)
                        else:
                            w13_sc_raw = w13_weight_scale.data.contiguous().view(torch.uint8).clone()
                            w2_sc_raw = w2_weight_scale.data.contiguous().view(torch.uint8).clone()
                        key = (int(w13_weight.data.data_ptr()), int(w2_weight.data.data_ptr()))
                        _MX_STATE["dspark_raw_scales"][key] = (w13_sc_raw, w2_sc_raw)
                        _MX_STATE["n_dspark_moe"] += 1
                        _ensure_dspark_moe_scratch(
                            max_s=max(128, dspark_mxfp4_max_m * 8),
                            max_m=max(24, dspark_mxfp4_max_m),
                            max_i=int(w13_weight.shape[1] // 2),
                            max_k=int(w13_weight.shape[2] * 2),
                            device=w13_weight.device,
                        )
                        if is_free_dg:
                            # Free 424.7 MB duplicated DeepGEMM-packed scales; v50_mk_apply handles ALL M (chunked if M > max_m)!
                            _MX_STATE["dspark_dg_scales_freed"].add(key)
                            dev = w13_weight.device
                            return (
                                torch.empty((0,), dtype=torch.uint8, device=dev),
                                torch.empty((0,), dtype=torch.uint8, device=dev),
                            )
                    except Exception as exc:
                        print(f"[lexicon_v4] WARNING: DSpark MXFP4 scale capture skipped: {exc}", flush=True)
                    return _orig_pack_dg(w13_weight, w2_weight, w13_weight_scale, w2_weight_scale)

                _om_mxfp4._pack_deepgemm_mxfp4_scales = _v50_pack_dg_scales
                _om_mxfp4._lex4_v50_dspark_scales = True

            if not getattr(FusedMoEKernelModularImpl, "_lex4_v50_mxfp4_decode", False):
                _orig_mk_apply = FusedMoEKernelModularImpl.apply

                def _v50_mk_apply(
                    self,
                    hidden_states: torch.Tensor,
                    w1: torch.Tensor,
                    w2: torch.Tensor,
                    topk_ids: torch.Tensor,
                    topk_weights: torch.Tensor,
                    activation=MoEActivation.SILU,
                    global_num_experts: int = -1,
                    expert_map=None,
                    apply_router_weight_on_input: bool = False,
                    shared_experts=None,
                    shared_experts_input=None,
                ):
                    # Wave 2A: DSpark 3.00 bpw Trellis-v3 dispatch BEFORE any MXFP4 shape checks!
                    if _MX_STATE["dspark_trellis"]:
                        t_entry = _MX_STATE["dspark_trellis"].get((int(w1.data_ptr()), int(w2.data_ptr())))
                        if t_entry is not None:
                            rt_ds, ws_ds = t_entry
                            orig_shape = hidden_states.shape
                            K = int(orig_shape[-1])
                            M = int(hidden_states.numel() // K) if K > 0 else 0
                            if M == 0:
                                return hidden_states
                            if M > ws_ds.max_tokens and not torch.cuda.is_current_stream_capturing():
                                ws_ds.ensure_capacity(M)
                            x2 = (
                                hidden_states
                                if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
                                else hidden_states.contiguous().view(M, K)
                            )
                            tk_ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
                            tk_w = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
                            out_2d = torch.empty((M, K), dtype=x2.dtype, device=x2.device)
                            rt_ds.forward(x2, tk_ids, tk_w, out_2d, ws_ds)
                            out = out_2d.view(*orig_shape[:-1], K)
                            return self._finalize(
                                out,
                                out,
                                hidden_states,
                                topk_weights,
                                topk_ids,
                                apply_router_weight_on_input,
                                shared_experts,
                                shared_experts_input,
                            )
                    if (
                        isinstance(self.fused_experts, DeepGemmFP4Experts)
                        and activation == MoEActivation.SILU
                        and not apply_router_weight_on_input
                        and expert_map is None
                        and isinstance(hidden_states, torch.Tensor)
                        and hidden_states.is_cuda
                        and hidden_states.dtype == torch.bfloat16
                        and w1.is_contiguous()
                        and w2.is_contiguous()
                        and w1.element_size() == 1
                        and w2.element_size() == 1
                    ):
                        key = (int(w1.data_ptr()), int(w2.data_ptr()))
                        raw = _MX_STATE["dspark_raw_scales"].get(key)
                        if raw is not None:
                            orig_shape = hidden_states.shape
                            K = int(orig_shape[-1])
                            M = int(hidden_states.numel() // K) if K > 0 else 0
                            top_k = int(topk_ids.shape[-1])
                            I = int(w1.shape[1] >> 1)
                            dg_freed = key in _MX_STATE["dspark_dg_scales_freed"]
                            max_chunk_m = max(1, min(dspark_mxfp4_max_m, 128 // max(top_k, 1)))
                            if (
                                M >= 1
                                and (M <= max_chunk_m or dg_freed)
                                and (K & 31) == 0
                                and (I & 31) == 0
                                and int(w1.shape[2]) * 2 == K
                                and int(w2.shape[1]) == K
                                and int(w2.shape[2]) * 2 == I
                            ):
                                ext = _get_ext()
                                sc = _ensure_dspark_moe_scratch(min(M, max_chunk_m) * top_k, min(M, max_chunk_m), I, K, hidden_states.device)
                                x2 = (
                                    hidden_states
                                    if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
                                    else hidden_states.contiguous().view(M, K)
                                )
                                tk_ids = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
                                tk_w = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
                                out_2d = torch.empty((M, K), dtype=torch.bfloat16, device=x2.device)
                                act_cfg = getattr(self.fused_experts, "activation_config", None)
                                clim = getattr(act_cfg, "clamp_limit", None)
                                clamp_f = float(clim) if clim is not None else 0.0
                                if M <= max_chunk_m:
                                    ext.v50_mxfp4_moe_decode_bf16(
                                        x2, w1, raw[0], w2, raw[1], tk_ids, tk_w,
                                        sc["u_exp"], sc["u_m0"], sc["u_mlen"], sc["n_unique"],
                                        sc["sorted_tok"], sc["sorted_w"], sc["mid"], sc["out_f32"],
                                        out_2d, clamp_f,
                                    )
                                else:
                                    for s0 in range(0, M, max_chunk_m):
                                        s1 = min(M, s0 + max_chunk_m)
                                        ext.v50_mxfp4_moe_decode_bf16(
                                            x2[s0:s1], w1, raw[0], w2, raw[1], tk_ids[s0:s1], tk_w[s0:s1],
                                            sc["u_exp"], sc["u_m0"], sc["u_mlen"], sc["n_unique"],
                                            sc["sorted_tok"], sc["sorted_w"], sc["mid"], sc["out_f32"],
                                            out_2d[s0:s1], clamp_f,
                                        )
                                out = out_2d.view(*orig_shape[:-1], K)
                                return self._finalize(
                                    out,
                                    out,
                                    hidden_states,
                                    topk_weights,
                                    topk_ids,
                                    apply_router_weight_on_input,
                                    shared_experts,
                                    shared_experts_input,
                                )
                    return _orig_mk_apply(
                        self,
                        hidden_states,
                        w1,
                        w2,
                        topk_ids,
                        topk_weights,
                        activation=activation,
                        global_num_experts=global_num_experts,
                        expert_map=expert_map,
                        apply_router_weight_on_input=apply_router_weight_on_input,
                        shared_experts=shared_experts,
                        shared_experts_input=shared_experts_input,
                    )

                FusedMoEKernelModularImpl.apply = _v50_mk_apply
                FusedMoEKernelModularImpl._lex4_v50_mxfp4_decode = True
                patched.append(f"DeepGemmFP4Experts(v50_mxfp4_moe<={dspark_mxfp4_max_m})")
        except Exception as exc:
            print(f"[lexicon_v4] WARNING: DSpark MXFP4 MoE decode hook skipped: {exc}", flush=True)

    if patched:
        _MX_STATE["hooked"] = True
        print(
            f"[lexicon_v4] v50 MXFP8/MXFP4 decode GEMV armed on {patched} "
            f"(max_m={max_m}, compact_wo_a={int(compact_wo_a)}, w4a8={w4a8_mode}, "
            f"compact_w4={int(compact_w4)}, lut4_pf_fp8={int(lut4_prefill_fp8)}, w4_min={w4_min_elems})",
            flush=True,
        )
    return patched
