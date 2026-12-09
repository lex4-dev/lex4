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


def quantize_weight_per_channel_i8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization `[N, K]` -> `(w_i8 [N, K], scale_f32 [N])`."""
    wf = weight.detach().to(torch.float32)
    row_max = wf.abs().amax(dim=1)
    scale = (row_max / 127.0).clamp(min=1e-12)
    q = torch.clamp(torch.round(wf / scale.unsqueeze(1)), -127.0, 127.0).to(torch.int8).contiguous()
    return q, scale.to(torch.float32).contiguous()


def quantize_weight_per_channel_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 E4M3 quantization `[N, K]` -> `(w_fp8 [N, K], scale_f32 [N])`."""
    wf = weight.detach().to(torch.float32)
    row_max = wf.abs().amax(dim=1)
    scale = (row_max / 448.0).clamp(min=1e-12)
    q = (wf / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale.to(torch.float32).contiguous()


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
    pad64_small_m: bool = True,
) -> torch.Tensor:
    """INT8 linear forward:
      - M <= gemv_max_m: zero-alloc W8A16 CUDA GEMV (exact BF16 activations, 241-326 GB/s)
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
    if M <= gemv_max_m and (K & 15) == 0:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x2.device)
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

    if w_pf_fp8 is not None and w_pf_sc_row is not None:
        m_pad = 64 if (pad64_small_m and M < 64) else ((M + 15) & ~15)
        x_fp8, x_sc = _get_fp8_act_bufs(m_pad, K, x2.device)
        ext.v44_quant_bf16_to_fp8_row(x2, x_fp8, x_sc)
        out = torch._scaled_mm(x_fp8, w_pf_fp8.t(), scale_a=x_sc, scale_b=w_pf_sc_row, out_dtype=torch.bfloat16)
        if m_pad != M:
            out = out[:M]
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


def _make_method_classes(gemv_max_m: int, fp8_gemv_max_m: int, int8_mm_max_m: int, pad64_small_m: bool = True):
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
                gemv_max_m=max(gemv_max_m, 12),
                int8_mm_max_m=max(int8_mm_max_m, 64),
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

    return Lex4W8A16LinearMethod(), Lex4FP8LinearMethod(), Lex4W8A16LMHeadMethod(), Lex4FP8LMHeadMethod()


def _convert_module_to_i8(
    mod: nn.Module,
    method_obj,
    *,
    keep_bf16: bool = False,
    keep_fp8_prefill: bool = False,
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
    if keep_fp8_prefill and (N & 15) == 0:
        w_fp8, w_fsc = quantize_weight_per_channel_fp8(w)
        mod.register_buffer("lex4_w_pf_fp8", w_fp8)
        mod.register_buffer("lex4_w_pf_sc_row", w_fsc.view(1, N))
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
    keep_bf16_hc_prefill = env_get("LEX4_PREFILL_HC_BF16", "LEXICON_PREFILL_HC_BF16", "0") == "1"
    keep_fp8_prefill = env_get("LEX4_PREFILL_DENSE_FP8", "LEXICON_PREFILL_DENSE_FP8", "0") == "1"
    keep_fp8_hc_prefill = env_get("LEX4_PREFILL_HC_FP8", "LEXICON_PREFILL_HC_FP8", "0") == "1"
    gemv_max_m = int(env_get("LEX4_W8A16_GEMV_MAX_M", "LEXICON_W8A16_GEMV_MAX_M", "8"))
    int8_mm_max_m = int(env_get("LEX4_INT8_MM_MAX_M", "LEXICON_INT8_MM_MAX_M", "64"))
    fp8_gemv_max_m = int(env_get("LEX4_FP8_GEMV_MAX_M", "LEXICON_FP8_GEMV_MAX_M", "8"))
    pad64_small_m = env_get("LEX4_FP8_PAD64", "LEXICON_FP8_PAD64", "1") != "0"

    i8_method, fp8_method, i8_head_method, fp8_head_method = _make_method_classes(
        gemv_max_m, fp8_gemv_max_m, int8_mm_max_m, pad64_small_m=pad64_small_m
    )

    if enable_hc:
        _disable_fused_hc_bf16_paths(target_model)

    n_fp8 = 0
    n_i8 = 0
    n_draft = 0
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
                old_b += ob
                new_b += nb
        elif kind == "fp8_head":
            ob, nb = _convert_module_to_fp8(mod, fp8_head_method)
            if ob > 0:
                n_fp8 += 1
                old_b += ob
                new_b += nb
        elif kind == "i8_head":
            ob, nb = _convert_module_to_i8(mod, i8_head_method)
            if ob > 0:
                n_i8 += 1
                old_b += ob
                new_b += nb
        else:
            is_core = any(tag in name for tag in _CORE_DENSE_TAGS)
            is_hc = "hyper_connection" in name
            ob, nb = _convert_module_to_i8(
                mod,
                i8_method,
                keep_bf16=((keep_bf16_prefill and is_core) or (keep_bf16_hc_prefill and is_hc)),
                keep_fp8_prefill=((keep_fp8_prefill and is_core) or (keep_fp8_hc_prefill and is_hc)),
            )
            if ob > 0:
                n_i8 += 1
                old_b += ob
                new_b += nb

    if draft_model is not None and enable_draft:
        for name, mod in draft_model.named_modules():
            if not isinstance(mod, LinearBase):
                continue
            if not _should_quantize_draft_linear(name):
                continue
            if enable_fp8_draft:
                ob, nb = _convert_module_to_fp8(mod, fp8_method)
            else:
                ob, nb = _convert_module_to_i8(mod, i8_method, keep_fp8_prefill=keep_fp8_prefill)
            if ob > 0:
                n_draft += 1
                old_b += ob
                new_b += nb

    # Pre-allocate fixed-address FP8/INT8 activation scratch BEFORE CUDA graph capture!
    # K=12288 covers draft_model.model.fc (K=10240) as well as all target dense/HC projections.
    if first_dev is not None and (
        enable_fp8_dense or enable_fp8_draft or enable_fp8_lmhead or keep_fp8_prefill or keep_fp8_hc_prefill
    ):
        _get_fp8_act_bufs(8192, 12288, first_dev)
    if first_dev is not None and (int8_mm_max_m > gemv_max_m or (enable_lmhead and not enable_fp8_lmhead)):
        _get_i8_act_bufs(max(64, (int8_mm_max_m + 7) & ~7), 12288, first_dev)
    if first_dev is not None and (n_i8 > 0 or n_draft > 0):
        _get_dequant_buf(16384 * 2048, first_dev)

    _get_ext()
    if first_dev is not None and env_get("LEX4_SM121_HC_FUSED", "LEXICON_SM121_HC_FUSED", "0") == "1":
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
        f"i8_gemv<={gemv_max_m}, i8_mm<={int8_mm_max_m}, fp8_gemv<={fp8_gemv_max_m}, "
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
    _mr.GPUModelRunner._lex4_w8a16_hook = True
    _W8_STATE["hooked"] = True
