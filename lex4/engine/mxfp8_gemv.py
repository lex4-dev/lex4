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
    "wo_a_buf": None,
    "w4_i8_buf": None,
    "w4_sc_buf": None,
    "w4_s16_buf": None,
    "w4_s32_buf": None,
    "retired_bufs": [],
    "n_fi": 0,
    "n_w4": 0,
    "w4_bytes": 0,
    "n_wo_a": 0,
    "n_emul": 0,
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


def _is_dspark_layer(layer: torch.nn.Module, orig_n: int, K: int) -> bool:
    prefix = str(getattr(layer, "prefix", "") or "")
    if prefix:
        if not prefix.startswith("language_model."):
            return True
        if any(tag in prefix for tag in ("mtp.", "dspark", "main_proj", "context_wkv")):
            return True
    return K == 15360 or (orig_n == 3072 and K == 5120)


def _get_wo_a_dequant_buf(shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    need = int(shape[0]) * int(shape[1])
    buf = _MX_STATE["wo_a_buf"]
    if buf is not None and buf.device == device and buf.numel() >= need:
        return buf[:need].view(shape)
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return torch.empty(shape, dtype=torch.bfloat16, device=device)
    buf = torch.empty((need,), dtype=torch.bfloat16, device=device)
    _MX_STATE["wo_a_buf"] = buf
    return buf.view(shape)


def _ensure_wo_a_buf_cap(numel: int, device: torch.device) -> None:
    buf = _MX_STATE["wo_a_buf"]
    if buf is None or buf.device != device or buf.numel() < numel:
        _MX_STATE["wo_a_buf"] = torch.empty((numel,), dtype=torch.bfloat16, device=device)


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
    compact_wo_a = env_get("LEX4_MXFP8_WO_A_COMPACT", "LEXICON_MXFP8_WO_A_COMPACT", "1") != "0"
    w4a8_mode = (env_get("LEX4_MXFP8_W4A8", "LEXICON_MXFP8_W4A8", "0") or "0").strip().lower()
    if w4a8_mode in ("1", "true", "on", "lut4", "w4a16", "rht32_lut4"):
        w4a8_mode = "rht32_lut4"
    elif w4a8_mode not in ("asym16", "sym32"):
        w4a8_mode = "0"
    w4_min_elems = int(env_get("LEX4_MXFP8_W4A8_MIN_ELEMS", "LEXICON_MXFP8_W4A8_MIN_ELEMS", "11000000") or "11000000")
    compact_w4 = env_get("LEX4_MXFP8_W4A8_COMPACT", "LEXICON_MXFP8_W4A8_COMPACT", "1") != "0"
    exempt_dspark = env_get("LEX4_MXFP8_W4_EXEMPT_DSPARK", "LEXICON_MXFP8_W4_EXEMPT_DSPARK", "1") != "0"
    keep_wqb_rope = env_get("LEX4_MXFP8_WQB_ROPE_EXACT", "LEXICON_MXFP8_WQB_ROPE_EXACT", "1") != "0"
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
                if exempt_dspark and _is_dspark_layer(layer, orig_n, K):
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
                        # Preserve exact MXFP8 for DeepSeek-V4.1 `attn.wq_b` RoPE rows ([H, 448:512], +0.105 GB)
                        prefix = str(getattr(layer, "prefix", "") or "")
                        if keep_wqb_rope and prefix.endswith(".attn.wq_b") and (orig_n % 512) == 0:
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
                        if w4a8_mode != "rht32_lut4":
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
                    if M <= max_m:
                        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
                        if w4_m == "rht32_lut4":
                            ext.v49_rht32_lut4_w4a16_gemv_coop(x2, w_q4_c, w_q4_sc, out)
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
                    # Prefill / large-M: chunked fast W4->BF16 dequant into single shared scratch + cuBLAS BF16
                    n_chunk = 8192
                    if N <= n_chunk:
                        w_buf = _get_wo_a_dequant_buf((N, K), x2.device)
                        if w4_m == "rht32_lut4":
                            ext.v49_rht32_lut4_dequant_bf16(w_q4_c, w_q4_sc, w_buf)
                        elif w_q4_sc.ndim == 3:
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
                            if w4_m == "rht32_lut4":
                                ext.v49_rht32_lut4_dequant_bf16(w_q4_c[n0:n1], w_q4_sc[n0:n1], w_buf)
                            elif w_q4_sc.ndim == 3:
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
                                    ext.v49_rht32_lut4_w4a16_gemv_coop(x2, w_q4, w_q4_sc, out)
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
                            if w4a8_mode != "rht32_lut4":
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
                    if (
                        1 <= M <= max_m
                        and o_proj_input.dtype == torch.bfloat16
                        and (K & 31) == 0
                        and n_tot == n_groups * o_lora_rank
                        and k_tot == K
                        and (wo_m == "rht32_lut4" or M * n_groups <= int(_MX_STATE["w4_sc_buf"].numel()))
                    ):
                        x3 = o_proj_input if o_proj_input.is_contiguous() else o_proj_input.contiguous()
                        if wo_m == "rht32_lut4":
                            ext.v49_rht32_lut4_bmm_w4a16_gemv_coop(x3, w_q4, w_q4_sc, z)
                        else:
                            mg = M * n_groups
                            x_i8 = _MX_STATE["w4_i8_buf"][: mg * K].view(mg, K)
                            x_sc = _MX_STATE["w4_sc_buf"][:mg]
                            x_s32 = _MX_STATE["w4_s32_buf"][: mg * (K >> 5)].view(mg, K >> 5)
                            ext.v46_quant_bf16_to_i8_sum32(x3.view(mg, K), x_i8, x_sc, x_s32)
                            ext.v48_w4a8_bmm_gemv_dp4a(x_i8, x_sc, x_s32, w_q4, w_q4_sc, z)
                    else:
                        w_buf = _get_wo_a_dequant_buf((n_tot, k_tot), o_proj_input.device)
                        if wo_m == "rht32_lut4":
                            ext.v49_rht32_lut4_dequant_bf16(w_q4, w_q4_sc, w_buf)
                        else:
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

    if patched:
        _MX_STATE["hooked"] = True
        print(
            f"[lexicon_v4] v48 MXFP8 decode GEMV armed on {patched} "
            f"(max_m={max_m}, compact_wo_a={int(compact_wo_a)}, w4a8={w4a8_mode}, "
            f"compact_w4={int(compact_w4)}, w4_min={w4_min_elems})",
            flush=True,
        )
    return patched
