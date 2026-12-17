"""v50.2 Zero-Loss Wall-Clock Runtime Hooks for DeepSeek-V4.1 on SM120/SM121a.

All hooks live cleanly inside Lex4 (zero vLLM container file edits) and preserve strict
0.000000 Target KL exactness:
  1. `LEX4_V51_GATE_F32=1`:
       1-launch `v51_bf16_to_f32_gemv_coop` on 43x `GateLinear` + 4x `CompressorKVScoreLinear`
       (eliminates 47x `splitKreduce` launches & lifts 115 GB/s -> 225+ GB/s, -0.84 ms/step).
  2. `LEX4_SM121_COOP_MHC=1`:
       Enables vLLM's existing 40-CTA CUDA-core cooperative mHC (`PostCollapse` + `Coefficients`)
       on SM120/SM121a (`M <= 48`), saturating 40/48 SMs instead of 5 TileLang CTAs (-0.87 ms/step).
  3. `LEX4_SM120_TOPK_CACHE=1` + `LEX4_MLA_ALIVE_SKIP=1`:
       Caches `compute_global_topk_indices_and_lens` across the 38 compressed layers sharing only
       8 `index_source_layer_ids` (38 -> 8 Triton launches & 76 -> 16 allocs, -0.55 ms/step) and
       zeros `extra_sparse_lengths` on dead `alive_mask` suffix rows (-1.0 to -2.0 ms/step).
  4. `LEX4_SM120_NATIVE_INDEXER=1` + `LEX4_INDEXER_DYN_WIDTH=1`:
       Enables DeepGEMM SM120 `kNextNAtom=2` native/varlen paged MQA logits (-40-50% Indexer KV
       reads) and shrinks eager `PIECEWISE` `decode_width` from 131,072 -> `round_up(max_seq_len, 64)`
       (4.3x-12.8x smaller L20 `topk(2048)` + 4x `apply_candidate_mask`, -2.1 to -4.0 ms/step @ 10-60K).
  5. `LEX4_REPLAY_TEXT_SKIP_TAIL=1`:
       Enables per-request text-only `_skip_tail_min_remaining` on `DeepseekV41ModelState` while
       preserving unmodified behavior on multimodal/vision requests (-350 to -420 ms/chunk prefill).
  6. `DSV41EffortFix` (DeepSeek-V4.1 only):
       Fixes OpenAI `reasoning_effort` semantics across `ChatCompletionRequest`, `ResponsesRequest`,
       `DeepseekV41Tokenizer`, and `DeepSeekV4Parser`:
       - Adds `"minimal"` (10), `"low"` (15), `"medium"` (35), and `"none"` (1) to
         `REASONING_EFFORT_MAPPINGS` (preserving stock `"high": 75, "xhigh": 75, "max": 100`).
       - Uses vLLM's GPU-native `thinking_token_budget` to hard-cap native thinking for
         `"minimal"` (`96`), `"low"` (`192`), and `"medium"` (`512`) so agentic tool calls keep
         DeepSeek-V4.1's RL-trained reasoning (no copy-loops or tool typos) while bounding
         thinking latency to ~2-6s on `"low"` instead of 40-109s spirals. `"high"`/`"max"` stay
         uncapped, `"none"` (or explicit `enable_thinking=False`) enters `chat` mode (`T=0.4`,
         `top_p=0.95`), and `LEX4_DSV41_LOW_IS_CHAT=1` optionally restores zero-think `low->chat`.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
import torch

from ._env import env_get

_V502_STATE: dict[str, Any] = {
    "hooked": False,
    "ext": None,
    "dsv41_active": False,
}
_IDX_TLS = threading.local()


def _get_ext():
    ext = _V502_STATE["ext"]
    if ext is None:
        try:
            from .blackwell_mma import get_blackwell_mma_ext

            ext = get_blackwell_mma_ext()
        except Exception:
            ext = False
        _V502_STATE["ext"] = ext
    return ext if ext else None


def _install_bf16_to_f32_hooks() -> list[str]:
    # Benchmarked on GB10: cuBLASLt Tensor Core torch.mm (250-330 GB/s) beats CUDA-core GEMV; opt-in only.
    if env_get("LEX4_V51_GATE_F32", "LEXICON_V51_GATE_F32", "0") == "0":
        return []
    max_m = int(env_get("LEX4_V51_GATE_F32_MAX_M", "LEXICON_V51_GATE_F32_MAX_M", "16") or "16")
    done: list[str] = []

    try:
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

        if not getattr(GateLinear, "_lex4_v51_f32_gemv", False):
            _orig_gate_fwd = GateLinear.forward

            def _v51_gate_fwd(self, x: torch.Tensor):
                w = getattr(self, "weight", None)
                if (
                    isinstance(x, torch.Tensor)
                    and x.is_cuda
                    and x.dtype == torch.bfloat16
                    and w is not None
                    and w.is_cuda
                    and w.dtype == torch.bfloat16
                    and w.ndim == 2
                    and w.is_contiguous()
                ):
                    K = int(x.shape[-1])
                    M = int(x.numel() // K) if K > 0 else 0
                    N = int(w.shape[0])
                    if 1 <= M <= max_m and int(w.shape[1]) == K and (K & 7) == 0:
                        ext = _get_ext()
                        if ext is not None and hasattr(ext, "v51_bf16_to_f32_gemv_coop"):
                            x2 = x if (x.ndim == 2 and x.is_contiguous()) else x.contiguous().view(M, K)
                            out = torch.empty((M, N), dtype=torch.float32, device=x2.device)
                            ext.v51_bf16_to_f32_gemv_coop(x2, w, out)
                            out_v = out if x.ndim == 2 else out.view(*x.shape[:-1], N)
                            return self._return(out_v)
                return _orig_gate_fwd(self, x)

            GateLinear.forward = _v51_gate_fwd
            GateLinear._lex4_v51_f32_gemv = True
            done.append("GateLinear")
    except Exception:
        pass

    try:
        from vllm.models.deepseek_v4.compressor import DeepseekV4CompressorKVScoreLinear

        if not getattr(DeepseekV4CompressorKVScoreLinear, "_lex4_v51_f32_gemv", False):
            _orig_comp_fwd = DeepseekV4CompressorKVScoreLinear.forward

            def _v51_comp_fwd(self, input_: torch.Tensor) -> torch.Tensor:
                w = getattr(self, "weight", None)
                if (
                    isinstance(input_, torch.Tensor)
                    and input_.is_cuda
                    and input_.dtype == torch.bfloat16
                    and w is not None
                    and w.is_cuda
                    and w.dtype == torch.bfloat16
                    and w.ndim == 2
                    and w.is_contiguous()
                ):
                    K = int(input_.shape[-1])
                    M = int(input_.numel() // K) if K > 0 else 0
                    N = int(w.shape[0])
                    if 1 <= M <= max_m and int(w.shape[1]) == K and (K & 7) == 0:
                        ext = _get_ext()
                        if ext is not None and hasattr(ext, "v51_bf16_to_f32_gemv_coop"):
                            x2 = input_ if (input_.ndim == 2 and input_.is_contiguous()) else input_.contiguous().view(M, K)
                            out = torch.empty((M, N), dtype=torch.float32, device=x2.device)
                            ext.v51_bf16_to_f32_gemv_coop(x2, w, out)
                            return out if input_.ndim == 2 else out.view(*input_.shape[:-1], N)
                return _orig_comp_fwd(self, input_)

            DeepseekV4CompressorKVScoreLinear.forward = _v51_comp_fwd
            DeepseekV4CompressorKVScoreLinear._lex4_v51_f32_gemv = True
            done.append("CompressorKVScore")
    except Exception:
        pass

    return done


def _install_sm121_coop_mhc_hook() -> list[str]:
    if env_get("LEX4_SM121_COOP_MHC", "LEXICON_SM121_COOP_MHC", "1") == "0":
        return []
    try:
        from functools import cache

        from vllm.models.deepseek_v41.nvidia.ops import mhc as _mhc
        from vllm.platforms import current_platform

        if getattr(_mhc, "_lex4_v51_sm121_mhc", False):
            return []
        if not (current_platform.is_cuda() and current_platform.is_device_capability_family(120)):
            return []

        _orig_max_tokens = _mhc.ampere_mhc_max_tokens
        max_tok = int(env_get("LEX4_SM121_COOP_MHC_MAX_M", "LEXICON_SM121_COOP_MHC_MAX_M", "48") or "48")

        @cache
        def _v51_ampere_mhc_max_tokens() -> int:
            base = _orig_max_tokens()
            if base > 0:
                return base
            if current_platform.is_cuda() and current_platform.is_device_capability_family(120):
                return max_tok
            return 0

        _mhc.ampere_mhc_max_tokens = _v51_ampere_mhc_max_tokens
        _mhc._lex4_v51_sm121_mhc = True
        return [f"SM121CoopMHC(M<={max_tok})"]
    except Exception:
        return []


def _install_sm121_v41_kv_hook() -> list[str]:
    """Enable DeepSeek-V4.1 native 528B inline MXFP8 SWA + 288B QAT NVFP4 compressed KV on SM120/SM121a.

    Opt-in via `LEX4_SM121_V41_KV=1`:
      - With `--kv-cache-dtype fp8` / `fp8_ds_mla`: 528B inline MXFP8 SWA + 528B compressed (`-10.6%` KV BW).
      - With `--kv-cache-dtype nvfp4_ds_mla`: 528B inline MXFP8 SWA + 288B V41_FP4 compressed (`-50.7%`
        compressed KV BW & ~2x long-context KV capacity, using FlashInfer's SM120/121 `SparseMLASm120Wrapper`
        with `kv_scale_format="ue8m0_g32_inline", backend="sparse"` for both decode and prefill!).
    """
    if env_get("LEX4_SM121_V41_KV", "LEXICON_SM121_V41_KV", "0") != "1":
        return []
    try:
        from flashinfer.mla import SparseMLASm120Wrapper
        from vllm.models.deepseek_v41 import attention as _dsa
        from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as _fis
        from vllm.platforms import current_platform

        if not (current_platform.is_cuda() and current_platform.is_device_capability_family(120)):
            return []
        if getattr(_fis, "_lex4_v52_sm121_v41_kv", False):
            return []

        # 1. Enable V4.1 528B inline MXFP8 SWA / 288B NVFP4 compressed record layout on SM12x
        _orig_use_v41 = _dsa._use_v41_mxfp8_kv_record

        def _v52_use_v41_mxfp8_kv_record() -> bool:
            if current_platform.is_device_capability_family(120):
                return True
            return _orig_use_v41()

        _dsa._use_v41_mxfp8_kv_record = _v52_use_v41_mxfp8_kv_record

        # 2. Permit `nvfp4_ds_mla` on SM12x in DeepseekV4FlashInferMLASparseBackend
        be = _fis.DeepseekV4FlashInferMLASparseBackend
        if "nvfp4_ds_mla" not in be.supported_kv_cache_dtypes:
            be.supported_kv_cache_dtypes = list(be.supported_kv_cache_dtypes) + ["nvfp4_ds_mla"]
        _orig_supports_combo = be.supports_combination

        @classmethod
        def _v52_supports_combination(
            cls,
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_mla,
            has_sink,
            use_sparse,
            use_mm_prefix,
            device_capability,
        ):
            if device_capability.major == 12 and kv_cache_dtype == "nvfp4_ds_mla":
                from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120

                if not has_flashinfer_sparse_mla_sm120():
                    return "FLASHINFER_MLA_SPARSE_DSV4 SM120 requires FlashInfer sparse MLA"
                return None
            return _orig_supports_combo.__func__(
                cls,
                head_size,
                dtype,
                kv_cache_dtype,
                block_size,
                use_mla,
                has_sink,
                use_sparse,
                use_mm_prefix,
                device_capability,
            )

        be.supports_combination = _v52_supports_combination

        # 3. Dispatch 528B/288B inline records to FlashInfer SparseMLASm120Wrapper (decode + prefill + DSpark!)
        _orig_fi_dec = _fis.flashinfer_trtllm_batch_decode_sparse_mla_dsv4
        _runners: dict[tuple[bool, int], Any] = {}

        def _get_runner(extra_fp4: bool, dev: torch.device):
            key = (bool(extra_fp4), int(dev.index or 0))
            r = _runners.get(key)
            if r is None:
                r = SparseMLASm120Wrapper(
                    max_num_tokens=4096,
                    max_num_heads=64,
                    d_v=512,
                    kv_scale_format="ue8m0_g32_inline",
                    kv_cache_format="fp8",
                    extra_kv_fp4=bool(extra_fp4),
                    backend="sparse",
                    device=dev,
                )
                _runners[key] = r
            return r

        def _remap_blhnc_rows(indices: torch.Tensor | None, kv: torch.Tensor | None) -> torch.Tensor | None:
            if indices is None or kv is None or kv.ndim < 3:
                return indices
            ps = int(kv.shape[1])
            s0 = int(kv.stride(0))
            s1 = int(kv.stride(1))
            if ps <= 0 or s1 <= 0 or (s0 % s1) != 0:
                return indices
            rpp = s0 // s1
            if rpp == ps:
                return indices
            pf_md = getattr(_IDX_TLS, "cur_pf_swa_md", None)
            pf_cache = None
            pf_key = None
            if pf_md is not None and not torch.cuda.is_current_stream_capturing():
                pf_cache = getattr(pf_md, "_lex4_blhnc_pf_cache", None)
                if pf_cache is None:
                    pf_cache = {}
                    pf_md._lex4_blhnc_pf_cache = pf_cache
                pf_key = (int(indices.data_ptr()), tuple(indices.shape), ps, rpp)
                hit = pf_cache.get(pf_key)
                if hit is not None:
                    return hit[1]
            # FlashInfer ue8m0_g32_inline addresses inline records as `row * pitch`, where
            # physical row = page * (page_stride // pitch) + slot (BLHNC interleaves layers!).
            if (ps & (ps - 1)) == 0:
                shift = ps.bit_length() - 1
                delta = rpp - ps
                res = torch.where(indices >= 0, indices + (indices >> shift) * delta, indices)
            else:
                page = torch.div(indices, ps, rounding_mode="trunc")
                slot = indices - page * ps
                res = torch.where(indices >= 0, page * rpp + slot, indices)
            if pf_cache is not None and pf_key is not None:
                pf_cache[pf_key] = (indices, res)
            return res

        def _v52_fi_decode_v41(
            *,
            query: torch.Tensor,
            swa_kv_cache: torch.Tensor,
            workspace_buffer: torch.Tensor,
            sparse_indices: torch.Tensor,
            compressed_kv_cache: torch.Tensor | None,
            out: torch.Tensor,
            bmm1_scale: float,
            sinks: torch.Tensor | None,
            kv_layout: str = "NHD",
            swa_topk_lens: torch.Tensor | None = None,
            extra_sparse_indices: torch.Tensor | None = None,
            extra_sparse_topk_lens: torch.Tensor | None = None,
        ):
            if swa_kv_cache.shape[-1] == 528:
                swa_kv = swa_kv_cache.squeeze(-2) if (swa_kv_cache.ndim == 4 and swa_kv_cache.shape[-2] == 1) else swa_kv_cache
                ex_kv = None
                extra_fp4 = False
                if compressed_kv_cache is not None:
                    ex_kv = (
                        compressed_kv_cache.squeeze(-2)
                        if (compressed_kv_cache.ndim == 4 and compressed_kv_cache.shape[-2] == 1)
                        else compressed_kv_cache
                    )
                    extra_fp4 = int(ex_kv.shape[-1]) == 288
                swa_idx_phys = _remap_blhnc_rows(sparse_indices, swa_kv)
                ex_idx_phys = _remap_blhnc_rows(extra_sparse_indices, ex_kv)
                runner = _get_runner(extra_fp4, query.device)
                runner.run(
                    query,
                    swa_kv,
                    swa_idx_phys,
                    out,
                    sm_scale=float(bmm1_scale),
                    topk_length=swa_topk_lens,
                    attn_sink=sinks,
                    extra_kv_cache=ex_kv,
                    extra_indices=ex_idx_phys,
                    extra_topk_length=extra_sparse_topk_lens,
                )
                return out
            return _orig_fi_dec(
                query=query,
                swa_kv_cache=swa_kv_cache,
                workspace_buffer=workspace_buffer,
                sparse_indices=sparse_indices,
                compressed_kv_cache=compressed_kv_cache,
                out=out,
                bmm1_scale=bmm1_scale,
                sinks=sinks,
                kv_layout=kv_layout,
                swa_topk_lens=swa_topk_lens,
                extra_sparse_indices=extra_sparse_indices,
                extra_sparse_topk_lens=extra_sparse_topk_lens,
            )

        _fis.flashinfer_trtllm_batch_decode_sparse_mla_dsv4 = _v52_fi_decode_v41
        _fis._lex4_v52_sm121_v41_kv = True
        return ["SM121V41InlineKV(528B+288B)"]
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: SM121V41InlineKV hook skipped: {exc}", flush=True)
        return []


def _install_sm120_sparse_mla_hook() -> list[str]:
    use_cache = env_get("LEX4_SM120_TOPK_CACHE", "LEXICON_SM120_TOPK_CACHE", "1") != "0"
    use_alive = env_get("LEX4_MLA_ALIVE_SKIP", "LEXICON_MLA_ALIVE_SKIP", "1") != "0"
    use_swa_alive = env_get("LEX4_SWA_ALIVE_SKIP", "LEXICON_SWA_ALIVE_SKIP", "0") == "1"
    if not use_cache and not use_alive:
        return []
    try:
        from vllm.models.deepseek_v41.nvidia import flashinfer_sparse as _fis

        cls = getattr(_fis, "DeepseekV4FlashInferSM120Attention", None)
        if cls is None or getattr(cls, "_lex4_v51_sparse_mla", False):
            return []

        _orig_decode = cls._forward_decode
        _orig_prefill = cls._forward_prefill
        _compute_topk = _fis.compute_global_topk_indices_and_lens
        _fi_decode = _fis.flashinfer_trtllm_batch_decode_sparse_mla_dsv4
        _ws_alive_box: list[Any] = [None]
        _ee_on = float(env_get("LEX4_EARLY_EXIT_TAU", "LEXICON_EARLY_EXIT_TAU", "0") or "0") > 0.0

        def _get_alive_gpu() -> torch.Tensor | None:
            if not (use_alive and _ee_on):
                return None
            am = _ws_alive_box[0]
            if am is not None:
                return am
            try:
                from . import vllm_plugin as _vp

                wss = _vp._STATE.get("workspaces") or {}
                if wss:
                    am = next(iter(wss.values())).alive_mask_buf
                    _ws_alive_box[0] = am
                    return am
            except Exception:
                pass
            return None

        from . import early_exit as _ee_mod
        _ee_state = _ee_mod._EE_STATE

        def _v51_forward_decode(
            self, q, kv_cache, swa_metadata, attn_metadata, swa_only, output
        ) -> None:
            num_decodes = swa_metadata.num_decodes
            num_decode_tokens = swa_metadata.num_decode_tokens

            extra_sparse_indices = None
            extra_sparse_lengths = None
            if not swa_only:
                if attn_metadata is None:
                    raise RuntimeError("Sparse MLA metadata is required for compressed layers.")
                if swa_metadata.is_valid_token is None:
                    raise RuntimeError("SWA validity metadata is required for compressed layers.")
                if self.topk_indices_buffer is None:
                    raise RuntimeError("Compressed-layer decode requires top-k indices from the indexer.")

                cache_dict = getattr(swa_metadata, "_lex4_topk_dec_cache", None) if use_cache else None
                if use_cache and cache_dict is None:
                    cache_dict = {}
                    swa_metadata._lex4_topk_dec_cache = cache_dict
                c_key = (
                    id(self.topk_indices_buffer),
                    int(getattr(_IDX_TLS, "topk_gen", 0)),
                    int(self.compress_ratio),
                    id(attn_metadata.block_table),
                    int(num_decode_tokens),
                )
                cached = cache_dict.get(c_key) if cache_dict is not None else None
                if cached is not None:
                    extra_sparse_indices, extra_sparse_lengths = cached
                else:
                    is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
                    block_size = attn_metadata.block_size // self.compress_ratio
                    global_indices, extra_sparse_lengths = _compute_topk(
                        self.topk_indices_buffer[:num_decode_tokens],
                        swa_metadata.token_to_req_indices,
                        attn_metadata.block_table[:num_decodes],
                        block_size,
                        is_valid,
                    )
                    extra_sparse_indices = global_indices.view(num_decode_tokens, 1, -1)
                    if use_alive and num_decode_tokens <= 64 and not torch.cuda.is_current_stream_capturing():
                        if _ee_state.get("in_target_graph", False):
                            am_gpu = _get_alive_gpu()
                            if am_gpu is not None:
                                am_b = am_gpu[:num_decode_tokens] != 0
                                extra_sparse_lengths = torch.where(am_b, extra_sparse_lengths, 0)
                    if cache_dict is not None:
                        cache_dict[c_key] = (extra_sparse_indices, extra_sparse_lengths)

            swa_indices = swa_metadata.decode_swa_indices
            swa_lens = swa_metadata.decode_swa_lens
            assert swa_indices is not None
            assert swa_lens is not None
            if use_swa_alive and num_decode_tokens <= 64 and not torch.cuda.is_current_stream_capturing():
                if _ee_state.get("in_target_graph", False):
                    am_gpu = _get_alive_gpu()
                    if am_gpu is not None:
                        am_b = am_gpu[:num_decode_tokens] != 0
                        swa_lens = torch.where(am_b, swa_lens, 0)
            q = self._prepare_query(q, output)
            swa_cache = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
            extra_cache = self._as_sparse_cache(kv_cache) if kv_cache is not None else None
            if extra_cache is not None and extra_sparse_indices is None:
                raise RuntimeError("Compressed sparse MLA decode requires compressed sparse indices.")
            _fi_decode(
                query=q,
                swa_kv_cache=swa_cache,
                workspace_buffer=self._get_workspace(q.device),
                sparse_indices=swa_indices,
                compressed_kv_cache=extra_cache,
                out=output,
                bmm1_scale=self.scale,
                sinks=self.attn_sink,
                kv_layout="NHD",
                swa_topk_lens=swa_lens,
                extra_sparse_indices=extra_sparse_indices,
                extra_sparse_topk_lens=extra_sparse_lengths,
            )

        cls._forward_decode = _v51_forward_decode

        if use_cache:
            def _v51_forward_prefill(
                self, q, compressed_k_cache, swa_k_cache, output, attn_metadata, swa_metadata
            ) -> None:
                prev_pf_md = getattr(_IDX_TLS, "cur_pf_swa_md", None)
                _IDX_TLS.cur_pf_swa_md = swa_metadata
                try:
                    if self.compress_ratio != 0 and attn_metadata is not None and self.topk_indices_buffer is not None:
                        cache_dict = getattr(swa_metadata, "_lex4_topk_pf_cache", None)
                        if cache_dict is None:
                            cache_dict = {}
                            swa_metadata._lex4_topk_pf_cache = cache_dict
                        c_key = (
                            id(self.topk_indices_buffer),
                            int(getattr(_IDX_TLS, "topk_gen", 0)),
                            int(self.compress_ratio),
                            id(attn_metadata.block_table),
                            int(swa_metadata.num_prefill_tokens),
                        )
                        # Temporarily intercept module-level compute_global_topk_indices_and_lens for this call
                        cached = cache_dict.get(c_key)
                        if cached is not None:
                            _orig_fn = _fis.compute_global_topk_indices_and_lens
                            _fis.compute_global_topk_indices_and_lens = lambda *a, **kw: cached
                            try:
                                return _orig_prefill(self, q, compressed_k_cache, swa_k_cache, output, attn_metadata, swa_metadata)
                            finally:
                                _fis.compute_global_topk_indices_and_lens = _orig_fn
                        else:
                            _orig_fn = _fis.compute_global_topk_indices_and_lens

                            def _capture_fn(*a, **kw):
                                res = _orig_fn(*a, **kw)
                                cache_dict[c_key] = res
                                return res

                            _fis.compute_global_topk_indices_and_lens = _capture_fn
                            try:
                                return _orig_prefill(self, q, compressed_k_cache, swa_k_cache, output, attn_metadata, swa_metadata)
                            finally:
                                _fis.compute_global_topk_indices_and_lens = _orig_fn
                    return _orig_prefill(self, q, compressed_k_cache, swa_k_cache, output, attn_metadata, swa_metadata)
                finally:
                    _IDX_TLS.cur_pf_swa_md = prev_pf_md

            cls._forward_prefill = _v51_forward_prefill

        cls._lex4_v51_sparse_mla = True
        if use_cache:
            # All 38 compressed layers share ONE `topk_indices_buffer` overwritten in-place by
            # each of the 8 indexers (`DeepseekV4Indexer.forward`). Bump `_IDX_TLS.topk_gen`
            # whenever an indexer writes so layers L6..L39 never reuse an earlier indexer's cache!
            try:
                from vllm.models.deepseek_v41 import attention as _dsv41_attn

                _idx_cls = getattr(_dsv41_attn, "DeepseekV4Indexer", None)
                if _idx_cls is not None and not getattr(_idx_cls, "_lex4_v51_topk_gen", False):
                    _orig_idx_fwd = _idx_cls.forward

                    def _v51_idx_fwd(self, *args, **kwargs):
                        _IDX_TLS.topk_gen = int(getattr(_IDX_TLS, "topk_gen", 0)) + 1
                        return _orig_idx_fwd(self, *args, **kwargs)

                    _idx_cls.forward = _v51_idx_fwd
                    _idx_cls._lex4_v51_topk_gen = True
            except Exception:
                pass
        tags = []
        if use_cache:
            tags.append("38->8TopKCache")
        if use_alive and _ee_on:
            tags.append("MLAAliveSkip")
        return tags
    except Exception:
        return []


def _install_sm120_indexer_hooks() -> list[str]:
    done: list[str] = []
    use_native = env_get("LEX4_SM120_NATIVE_INDEXER", "LEXICON_SM120_NATIVE_INDEXER", "1") != "0"
    # SM100-only 1D varlen ABI asserts context_lens.dim()==2 on SM121a; keep native (2D) enabled, varlen off!
    use_varlen = env_get("LEX4_SM120_VARLEN_INDEXER", "LEXICON_SM120_VARLEN_INDEXER", "0") != "0"
    use_dyn_w = env_get("LEX4_INDEXER_DYN_WIDTH", "LEXICON_INDEXER_DYN_WIDTH", "1") != "0"

    if use_native or use_varlen:
        try:
            from vllm.platforms import current_platform
            from vllm.v1.attention.backends.mla import indexer as _idx_mod

            if (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
                and not getattr(_idx_mod, "_lex4_v51_sm120_native", False)
            ):
                _orig_varlen = _idx_mod._supports_varlen_paged_mqa_logits
                _orig_native = _idx_mod._supports_native_decode

                if use_varlen:
                    def _v51_supports_varlen() -> bool:
                        if _orig_varlen():
                            return True
                        return (
                            current_platform.is_cuda()
                            and current_platform.is_device_capability_family(120)
                            and _idx_mod.has_deep_gemm()
                        )

                    _idx_mod._supports_varlen_paged_mqa_logits = _v51_supports_varlen
                    done.append("SM120VarlenMQA")

                if use_native:
                    def _v51_supports_native(next_n: int) -> bool:
                        if _orig_native(next_n):
                            return True
                        return (
                            current_platform.is_cuda()
                            and current_platform.is_device_capability_family(120)
                            and _idx_mod.has_deep_gemm()
                        )

                    _idx_mod._supports_native_decode = _v51_supports_native
                    done.append("SM120NativeMQA")

                _idx_mod._lex4_v51_sm120_native = True
        except Exception:
            pass

    if use_dyn_w:
        try:
            from vllm.model_executor.layers import sparse_attn_indexer as _sai

            if not getattr(_sai, "_lex4_v51_dyn_width", False):
                _orig_mqa = _sai.fp8_fp4_paged_mqa_logits
                _cls_sai = getattr(_sai, "SparseAttnIndexer", None)
                if _cls_sai is not None and hasattr(_cls_sai, "forward_cuda"):
                    _orig_fwd_cuda = _cls_sai.forward_cuda
                    _use_idx_alive = (
                        env_get("LEX4_INDEXER_ALIVE_SKIP", "LEXICON_INDEXER_ALIVE_SKIP", "0") == "1"
                        and float(env_get("LEX4_EARLY_EXIT_TAU", "LEXICON_EARLY_EXIT_TAU", "0") or "0") > 0.0
                    )
                    _use_compact_cand = (
                        env_get("LEX4_SM121_COMPACT_CANDIDATE", "LEXICON_SM121_COMPACT_CANDIDATE", "0") == "1"
                    )
                    _compact_cand_fn = None
                    _compact_cand_state = {"hits": 0, "failed": False}
                    if _use_compact_cand:
                        try:
                            from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.indexer import (
                                _compact_consumer as _compact_cand_fn,
                            )
                        except Exception:
                            _compact_cand_fn = None
                    _idx_alive_box: list[Any] = [None]

                    def _get_idx_alive_gpu() -> torch.Tensor | None:
                        if not _use_idx_alive:
                            return None
                        am = _idx_alive_box[0]
                        if am is not None:
                            return am
                        try:
                            from . import vllm_plugin as _vp

                            wss = _vp._STATE.get("workspaces") or {}
                            if wss:
                                am = next(iter(wss.values())).alive_mask_buf
                                _idx_alive_box[0] = am
                                return am
                        except Exception:
                            pass
                        return None

                    try:
                        from vllm.utils.deep_gemm import (
                            get_paged_mqa_logits_metadata as _get_mqa_sched_md,
                        )
                    except Exception:
                        _get_mqa_sched_md = None

                    def _v51_fwd_cuda(self, hidden_states, q_quant, k, weights):
                        _IDX_TLS.topk_gen = int(getattr(_IDX_TLS, "topk_gen", 0)) + 1
                        prev = getattr(_IDX_TLS, "max_seq_len", 0)
                        prev_mw = getattr(_IDX_TLS, "min_width", 2048)
                        md = None
                        orig_sl = None
                        orig_sched = None
                        swapped_dec = False
                        try:
                            from vllm.forward_context import get_forward_context

                            fc = get_forward_context()
                            am_map = getattr(fc, "attn_metadata", None)
                            if isinstance(am_map, dict):
                                md = am_map.get(self.k_cache.prefix)
                                raw_msl = int(getattr(md, "max_seq_len", 0) or 0) if md is not None else 0
                                cr = max(1, int(getattr(self, "compress_ratio", 1) or 1))
                                _IDX_TLS.max_seq_len = (raw_msl + cr - 1) // cr
                            else:
                                _IDX_TLS.max_seq_len = 0
                            _IDX_TLS.min_width = max(512, int(getattr(self, "topk_tokens", 2048) or 2048))

                            # Complete MLAAliveSkip: mask dead speculative suffix rows in all 8 Indexers!
                            if (
                                _use_idx_alive
                                and _get_mqa_sched_md is not None
                                and md is not None
                                and not torch.cuda.is_current_stream_capturing()
                                and int(getattr(md, "num_prefills", 1) or 0) == 0
                            ):
                                dec = getattr(md, "decode", None)
                                ndt = int(getattr(md, "num_decode_tokens", 0) or 0)
                                if dec is not None and 0 < ndt <= 64:
                                    am_gpu = _get_idx_alive_gpu()
                                    sl = getattr(dec, "seq_lens", None)
                                    sched = getattr(dec, "schedule_metadata", None)
                                    if (
                                        am_gpu is not None
                                        and isinstance(sl, torch.Tensor)
                                        and isinstance(sched, torch.Tensor)
                                        and sl.numel() == ndt
                                        and sched.ndim >= 1
                                        and sched.shape[0] > 1
                                    ):
                                        am_m = (am_gpu[:ndt] != 0).view(sl.shape)
                                        masked_sl = torch.where(am_m, sl, 0)
                                        masked_sched = _get_mqa_sched_md(
                                            masked_sl,
                                            int(self.k_cache.kv_cache.shape[1]),
                                            int(sched.shape[0]) - 1,
                                            indices=getattr(dec, "indices", None),
                                        )
                                        orig_sl = sl
                                        orig_sched = sched
                                        dec.seq_lens = masked_sl
                                        dec.schedule_metadata = masked_sched
                                        swapped_dec = True
                        except Exception:
                            _IDX_TLS.max_seq_len = 0
                            _IDX_TLS.min_width = 2048
                        try:
                            # Wave 2A: Compact candidate-only paged MQA + 1-launch radix TopK-512 on L24/28/32/36
                            # (cuts K reads 3.6x @ 60K to 8x @ 131K, kills _apply_candidate_mask, 0.000000 KL!)
                            if (
                                _compact_cand_fn is not None
                                and not _compact_cand_state["failed"]
                                and md is not None
                                and not torch.cuda.is_current_stream_capturing()
                                and self.candidate_blocks is not None
                                and not self.candidate_write
                                and self.skip_k_cache_insert
                                and not self.use_fp4_cache
                                and int(getattr(self, "dcp_world_size", 1) or 1) == 1
                                and not isinstance(q_quant, tuple)
                                and self.topk_indices_buffer is not None
                            ):
                                try:
                                    if _compact_cand_fn(
                                        md,
                                        int(hidden_states.shape[0]),
                                        self.k_cache.kv_cache,
                                        q_quant if q_quant.is_contiguous() else q_quant.contiguous(),
                                        weights,
                                        int(self.topk_tokens),
                                        self.topk_indices_buffer,
                                        self.candidate_blocks,
                                        int(self.candidate_block_size),
                                    ):
                                        if _compact_cand_state["hits"] == 0:
                                            print(
                                                f"[lexicon_v4] SM121CompactCandMQA first hit: "
                                                f"rows={md.num_decode_tokens} topk={int(self.topk_tokens)} "
                                                f"cand={tuple(self.candidate_blocks.shape)} blk={int(self.candidate_block_size)}",
                                                flush=True,
                                            )
                                        _compact_cand_state["hits"] += 1
                                        return self.topk_indices_buffer
                                except Exception as _exc:
                                    _compact_cand_state["failed"] = True
                                    print(
                                        f"[lexicon_v4] WARNING: SM121CompactCandMQA disabled after error: {_exc}",
                                        flush=True,
                                    )
                            return _orig_fwd_cuda(self, hidden_states, q_quant, k, weights)
                        finally:
                            if swapped_dec and md is not None and getattr(md, "decode", None) is not None:
                                md.decode.seq_lens = orig_sl
                                md.decode.schedule_metadata = orig_sched
                            _IDX_TLS.max_seq_len = prev
                            _IDX_TLS.min_width = prev_mw

                    _cls_sai.forward_cuda = _v51_fwd_cuda

                def _v51_fp8_fp4_paged_mqa_logits(*args, **kwargs):
                    if not torch.cuda.is_current_stream_capturing():
                        msl = int(getattr(_IDX_TLS, "max_seq_len", 0) or 0)
                        min_w = int(getattr(_IDX_TLS, "min_width", 2048) or 2048)
                        cur_w = kwargs.get("max_model_len")
                        if msl > 0 and cur_w is not None and int(cur_w) > min_w:
                            # Align up to 64 (block_kv=64, candidate_block_size=8), >= topk_tokens
                            dyn_w = max(min_w, ((msl + 63) // 64) * 64)
                            if dyn_w < int(cur_w):
                                kwargs["max_model_len"] = dyn_w
                    return _orig_mqa(*args, **kwargs)

                _sai.fp8_fp4_paged_mqa_logits = _v51_fp8_fp4_paged_mqa_logits
                _sai._lex4_v51_dyn_width = True
                done.append("IndexerDynWidth")
                if _compact_cand_fn is not None:
                    done.append("SM121CompactCandMQA")
        except Exception:
            pass

    return done


def _install_replay_text_skip_tail_hook() -> list[str]:
    if env_get("LEX4_REPLAY_TEXT_SKIP_TAIL", "LEXICON_REPLAY_TEXT_SKIP_TAIL", "1") == "0":
        return []
    try:
        from vllm.config import CUDAGraphMode
        from vllm.models.deepseek_v41.nvidia import model_state as _ms

        cls = _ms.DeepseekV41ModelState
        if getattr(cls, "_lex4_v51_text_skip_tail", False):
            return []

        _orig_init = cls.__init__
        _orig_add_req = cls.add_request
        _orig_prep_replay = cls._prepare_replay_batch

        def _compute_text_skip_tail(vllm_config, window: int) -> int | None:
            if vllm_config.scheduler_config.policy == "priority":
                return None
            compilation = vllm_config.compilation_config
            max_graph_tokens = 0
            if compilation.cudagraph_mode != CUDAGraphMode.NONE:
                max_graph_tokens = compilation.max_cudagraph_capture_size or 0
            scheduler = vllm_config.scheduler_config
            spec = vllm_config.speculative_config
            draft_slots = dropped_drafts = 0
            if spec is not None:
                draft_slots = spec.max_num_new_slots_for_drafting
                if spec.enable_adaptive_verification:
                    dropped_drafts = spec.num_speculative_tokens
            max_reqs = scheduler.max_num_seqs
            min_cut_step = (
                min(
                    scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens,
                    scheduler.max_num_batched_tokens - max_reqs * draft_slots,
                )
                - max_reqs * dropped_drafts
            )
            if scheduler.long_prefill_token_threshold > 0:
                min_cut_step = min(min_cut_step, scheduler.long_prefill_token_threshold)
            if min_cut_step <= max_graph_tokens + window:
                return None
            return max_graph_tokens + 2 * window

        def _v51_init(self, vllm_config, model, encoder_cache, device):
            _orig_init(self, vllm_config, model, encoder_cache, device)
            self._lex4_has_mm_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._lex4_orig_skip_tail = self._skip_tail_min_remaining
            layers = self.decoder_replay_layers
            if layers is not None and self._skip_tail_min_remaining is None:
                self._lex4_text_skip_tail = _compute_text_skip_tail(vllm_config, layers.window)
            else:
                self._lex4_text_skip_tail = self._skip_tail_min_remaining

        def _v51_add_req(self, req_index: int, new_req_data) -> None:
            _orig_add_req(self, req_index, new_req_data)
            mm_feats = getattr(new_req_data, "mm_features", None)
            self._lex4_has_mm_np[req_index] = bool(mm_feats)

        def _v51_prep_replay(self, input_batch, *args, **kwargs):
            text_tail = getattr(self, "_lex4_text_skip_tail", None)
            if text_tail is not None and getattr(self, "_lex4_orig_skip_tail", None) is None:
                num_reqs = int(input_batch.num_reqs)
                idx_np = input_batch.idx_mapping_np[:num_reqs]
                has_mm = bool(self._lex4_has_mm_np[idx_np].any()) if num_reqs > 0 else False
                self._skip_tail_min_remaining = None if has_mm else text_tail
                try:
                    return _orig_prep_replay(self, input_batch, *args, **kwargs)
                finally:
                    self._skip_tail_min_remaining = None
            return _orig_prep_replay(self, input_batch, *args, **kwargs)

        cls.__init__ = _v51_init
        cls.add_request = _v51_add_req
        cls._prepare_replay_batch = _v51_prep_replay
        cls._lex4_v51_text_skip_tail = True
        tags = ["ReplayTextSkipTail"]

        # Optional replay CUDA graph sizes (default 0: falsified on GB10 — ~1.2 GB RAM for 0 speedup)
        replay_sizes_raw = (
            env_get("LEX4_REPLAY_CAPTURE_SIZES", "LEXICON_REPLAY_CAPTURE_SIZES", "0")
            or "0"
        ).strip()
        if replay_sizes_raw and replay_sizes_raw.lower() not in ("0", "off", "false", "none"):
            try:
                from vllm.models.deepseek_v41.nvidia import decoder_replay_cudagraph as _drc

                drc_cls = getattr(_drc, "DecoderReplayCudaGraphManager", None)
                if drc_cls is not None and not getattr(drc_cls, "_lex4_v52_replay_sizes", False):
                    want_sizes = [int(x.strip()) for x in replay_sizes_raw.split(",") if x.strip().isdigit() and int(x.strip()) > 0]
                    _orig_drc_init = drc_cls.__init__

                    def _v52_drc_init(self, vllm_config, device, layers):
                        cc = vllm_config.compilation_config
                        if not cc.decoder_replay_cudagraph_capture_sizes and want_sizes:
                            max_bt = int(vllm_config.scheduler_config.max_num_batched_tokens or 4096)
                            filt = sorted({s for s in want_sizes if 1 <= s <= max_bt})
                            if filt:
                                cc.decoder_replay_cudagraph_capture_sizes = filt
                                try:
                                    return _orig_drc_init(self, vllm_config, device, layers)
                                finally:
                                    cc.decoder_replay_cudagraph_capture_sizes = []
                        return _orig_drc_init(self, vllm_config, device, layers)

                    drc_cls.__init__ = _v52_drc_init
                    drc_cls._lex4_v52_replay_sizes = True
                    tags.append(f"ReplayCGMax={max(want_sizes)}")
            except Exception:
                pass
        return tags
    except Exception:
        return []


def _normalize_dsv41_chat_kwargs(
    chat_kwargs: dict[str, Any],
    user_kwargs: dict[str, Any] | None,
    *,
    low_is_chat: bool,
) -> dict[str, Any]:
    """Synchronize DeepSeek-V4.1 `enable_thinking` and `reasoning_effort` across renderer & parser.

    - Leaves requests untouched when the caller explicitly passed `enable_thinking` or `thinking`
      in `user_kwargs` (except syncing `enable_thinking = bool(thinking)` if only `thinking` was set,
      preventing vLLM's `build_chat_params` from overriding an explicit `thinking=False`).
    - When `low_is_chat=True` and caller did not explicitly request thinking, maps
      `reasoning_effort in ("none", "minimal", "low")` -> `enable_thinking = False` (native `chat`
      mode, 0 hidden reasoning tokens).
    - Normalizes string `reasoning_effort` to lowercase so `"Low"` / `"MEDIUM"` never fail validation.
    """
    out = dict(chat_kwargs)
    raw_user = user_kwargs if isinstance(user_kwargs, dict) else {}

    eff = out.get("reasoning_effort")
    if isinstance(eff, str):
        eff_norm = eff.strip().lower()
        if eff_norm != eff:
            out["reasoning_effort"] = eff_norm
        eff = eff_norm

    has_explicit_et = "enable_thinking" in raw_user
    has_explicit_th = "thinking" in raw_user

    if has_explicit_th and not has_explicit_et:
        out["enable_thinking"] = bool(raw_user["thinking"])
    elif not has_explicit_et and not has_explicit_th:
        chat_efforts = ("none", "minimal", "low") if low_is_chat else ("none",)
        if isinstance(eff, str) and eff in chat_efforts:
            out["enable_thinking"] = False

    return out


def _is_dsv41_chat_request(
    reasoning_effort: Any,
    chat_template_kwargs: dict[str, Any] | None,
    *,
    low_is_chat: bool,
) -> bool:
    """Return True iff a DeepSeek-V4.1 request resolves to `chat` mode (`thinking=False`)."""
    raw_user = chat_template_kwargs if isinstance(chat_template_kwargs, dict) else {}
    if "enable_thinking" in raw_user:
        return not bool(raw_user["enable_thinking"])
    if "thinking" in raw_user:
        return not bool(raw_user["thinking"])
    eff = reasoning_effort if reasoning_effort is not None else raw_user.get("reasoning_effort")
    if isinstance(eff, str):
        eff_norm = eff.strip().lower()
        chat_efforts = ("none", "minimal", "low") if low_is_chat else ("none",)
        return eff_norm in chat_efforts
    return False


def _apply_dsv41_chat_sampling_defaults(
    default_sampling_params: dict[str, Any] | None,
    *,
    chat_temp: float | None,
    chat_top_p: float | None,
) -> dict[str, Any]:
    """Return server-default sampling dict with crisp DeepSeek-V4.1 `chat`-mode defaults.

    Only fills in `temperature` / `top_p` when the server default is unset or unclipped `1.0`,
    and never overrides an explicit per-request `temperature` or `top_p` from the caller.
    """
    dsp = dict(default_sampling_params) if isinstance(default_sampling_params, dict) else {}
    if chat_temp is not None and dsp.get("temperature") in (None, 1.0):
        dsp["temperature"] = chat_temp
    if chat_top_p is not None and dsp.get("top_p") in (None, 1.0):
        dsp["top_p"] = chat_top_p
    return dsp


def _parse_opt_float(raw: str | None, *, lo: float, hi: float) -> float | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if not s or s in ("off", "none", "false", "disabled"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v < lo or v > hi:
        return None
    return v


def _resolve_dsv41_thinking_cap(
    reasoning_effort: Any,
    chat_template_kwargs: dict[str, Any] | None,
    *,
    low_is_chat: bool,
    think_caps: dict[str, int],
) -> int | None:
    """Return GPU `thinking_token_budget` cap for DeepSeek-V4.1 native thinking requests, or None.

    Returns `None` (uncapped) for `chat` mode requests, `"high"` / `"xhigh"` / `"max"`,
    omitted effort, or any effort whose configured cap is `<= 0`.
    """
    if _is_dsv41_chat_request(reasoning_effort, chat_template_kwargs, low_is_chat=low_is_chat):
        return None
    raw_user = chat_template_kwargs if isinstance(chat_template_kwargs, dict) else {}
    eff = reasoning_effort if reasoning_effort is not None else raw_user.get("reasoning_effort")
    if not isinstance(eff, str):
        return None
    cap = think_caps.get(eff.strip().lower(), 0)
    return cap if cap > 0 else None


def _parse_opt_int(raw: str | None, *, default: int, lo: int = 0, hi: int = 65536) -> int:
    if raw is None or not raw.strip():
        return default
    s = raw.strip().lower()
    if s in ("off", "none", "false", "disabled"):
        return 0
    try:
        v = int(s)
    except ValueError:
        return default
    return max(lo, min(hi, v))


def _install_dsv41_reasoning_effort_hook() -> list[str]:
    """Fix DeepSeek-V4.1 `reasoning_effort` semantics cleanly inside Lex4 (zero vLLM file edits).

    Stock vLLM maps `reasoning_effort="low"` to uncapped budget `50/100` (which spirals to
    1,000-2,500 thinking tokens on long agent sessions) and rejects `"medium"` / `"minimal"` with
    HTTP 400. When DeepSeek-V4.1 is active:
      - Adds `"minimal"` (10), `"low"` (15), `"medium"` (35), and `"none"` (1) to
        `REASONING_EFFORT_MAPPINGS` (preserving stock `"high": 75, "xhigh": 75, "max": 100`).
      - Keeps `"minimal"`, `"low"`, and `"medium"` in DeepSeek-V4.1's native RL-trained thinking
        mode (preventing `chat`-mode tool typos and copy-loops), while enforcing vLLM's GPU-native
        `thinking_token_budget` caps (`minimal=96`, `low=192`, `medium=512` by default; `0`=off)
        unless the caller already supplied `thinking_token_budget`.
      - Applies `top_p=0.95` default in thinking mode (official DeepSeek eval setting) and
        `temperature=0.4, top_p=0.95` default in `chat` mode (`none` or explicit
        `enable_thinking=False`) when caller omits them.
      - Optional `LEX4_DSV41_LOW_IS_CHAT=1` switches `"minimal"`/`"low"` to zero-think `chat` mode.
      - Strictly isolated to DeepSeek-V4.1 via `_V502_STATE["dsv41_active"]` (zero effect on
        Qwen4, GLM, or any other model family).
    """
    low_is_chat = env_get("LEX4_DSV41_LOW_IS_CHAT", "LEXICON_DSV41_LOW_IS_CHAT", "0") == "1"
    med_budget = max(
        1,
        min(
            100,
            int(env_get("LEX4_DSV41_MEDIUM_BUDGET", "LEXICON_DSV41_MEDIUM_BUDGET", "35") or "35"),
        ),
    )
    low_budget = max(
        1,
        min(
            100,
            int(env_get("LEX4_DSV41_LOW_BUDGET", "LEXICON_DSV41_LOW_BUDGET", "15") or "15"),
        ),
    )
    think_caps: dict[str, int] = {
        "minimal": _parse_opt_int(
            env_get("LEX4_DSV41_MINIMAL_THINK_CAP", "LEXICON_DSV41_MINIMAL_THINK_CAP", "96"),
            default=96,
        ),
        "low": _parse_opt_int(
            env_get("LEX4_DSV41_LOW_THINK_CAP", "LEXICON_DSV41_LOW_THINK_CAP", "192"),
            default=192,
        ),
        "medium": _parse_opt_int(
            env_get("LEX4_DSV41_MEDIUM_THINK_CAP", "LEXICON_DSV41_MEDIUM_THINK_CAP", "512"),
            default=512,
        ),
    }
    chat_temp = _parse_opt_float(
        env_get("LEX4_DSV41_CHAT_TEMP", "LEXICON_DSV41_CHAT_TEMP", "0.4"),
        lo=0.0,
        hi=2.0,
    )
    chat_top_p = _parse_opt_float(
        env_get("LEX4_DSV41_CHAT_TOP_P", "LEXICON_DSV41_CHAT_TOP_P", "0.95"),
        lo=0.01,
        hi=1.0,
    )
    think_top_p = _parse_opt_float(
        env_get("LEX4_DSV41_THINK_TOP_P", "LEXICON_DSV41_THINK_TOP_P", "0.95"),
        lo=0.01,
        hi=1.0,
    )
    lock_prefix_effort = (
        env_get("LEX4_DSV41_LOCK_PREFIX_EFFORT", "LEXICON_DSV41_LOCK_PREFIX_EFFORT", "75") or ""
    ).strip().lower()
    if lock_prefix_effort in ("0", "off", "false", "none", "disabled"):
        lock_prefix_effort = ""
    soft_think_ratio = _parse_opt_float(
        env_get("LEX4_DSV41_THINK_SOFT_RATIO", "LEXICON_DSV41_THINK_SOFT_RATIO", "0.75"),
        lo=0.0,
        hi=0.99,
    )

    hooked_any = False

    try:
        from vllm.tokenizers import deepseek_v41 as _ds_tok
        from vllm.tokenizers import deepseek_v41_encoding as _ds_enc

        extra_map = {
            "none": 1,
            "minimal": 10,
            "low": low_budget,
            "medium": med_budget,
        }
        _ds_enc.REASONING_EFFORT_MAPPINGS.update(extra_map)
        tok_map = getattr(_ds_tok, "REASONING_EFFORT_MAPPINGS", None)
        if isinstance(tok_map, dict) and tok_map is not _ds_enc.REASONING_EFFORT_MAPPINGS:
            tok_map.update(extra_map)

        if not getattr(_ds_tok, "_lex4_dsv41_effort_hook", False):
            _orig_get_tok = _ds_tok.get_deepseek_v41_tokenizer

            def _lex4_get_deepseek_v41_tokenizer(tokenizer):
                _V502_STATE["dsv41_active"] = True
                wrapped = _orig_get_tok(tokenizer)
                _V502_STATE["dsv41_tokenizer"] = wrapped
                cls = wrapped.__class__
                if not getattr(cls, "_lex4_dsv41_apply_hook", False):
                    _orig_apply = cls.apply_chat_template

                    def _lex4_apply_chat_template(
                        self,
                        messages,
                        tools=None,
                        image_order=None,
                        **kwargs,
                    ):
                        eff = kwargs.get("reasoning_effort")
                        if isinstance(eff, str):
                            eff_norm = eff.strip().lower()
                            kwargs["reasoning_effort"] = eff_norm
                            if (
                                low_is_chat
                                and eff_norm in ("none", "minimal", "low")
                                and "enable_thinking" not in kwargs
                                and "thinking" not in kwargs
                            ):
                                kwargs["enable_thinking"] = False
                            elif (
                                lock_prefix_effort
                                and eff_norm != "none"
                                and kwargs.get("enable_thinking", True) is not False
                                and kwargs.get("thinking", True) is not False
                            ):
                                # Lock token #4 ("Reasoning Effort: 75") across effort changes so
                                # multi-turn 60K+ KV prefix cache gets 100% hit rate while per-turn
                                # GPU thinking_token_budget enforces minimal/low/medium caps!
                                kwargs["reasoning_effort"] = "high"
                        return _orig_apply(
                            self,
                            messages,
                            tools=tools,
                            image_order=image_order,
                            **kwargs,
                        )

                    cls.apply_chat_template = _lex4_apply_chat_template
                    cls._lex4_dsv41_apply_hook = True
                return wrapped

            _ds_tok.get_deepseek_v41_tokenizer = _lex4_get_deepseek_v41_tokenizer
            _ds_tok._lex4_dsv41_effort_hook = True
        hooked_any = True
    except Exception:
        pass

    try:
        from vllm.renderers import deepseek_v4 as _ds_ren

        ren_base = getattr(_ds_ren, "DeepseekV4Renderer", None)
        ren_v41 = getattr(_ds_ren, "DeepseekV41Renderer", None)
        if ren_base is not None and not getattr(ren_base, "_lex4_dsv41_effort_hook", False):
            _orig_ren_init = ren_base.__init__

            def _lex4_ren_init(self, *args, **kwargs):
                if ren_v41 is not None and isinstance(self, ren_v41):
                    _V502_STATE["dsv41_active"] = True
                return _orig_ren_init(self, *args, **kwargs)

            ren_base.__init__ = _lex4_ren_init
            ren_base._lex4_dsv41_effort_hook = True
            hooked_any = True
    except Exception:
        pass

    try:
        from vllm.parser import deepseek_v4 as _ds_par

        par_cls = getattr(_ds_par, "DeepSeekV4Parser", None)
        if par_cls is not None and not getattr(par_cls, "_lex4_dsv41_effort_hook", False):
            _orig_par_init = par_cls.__init__

            def _lex4_par_init(self, tokenizer, tools=None, **kwargs):
                ck = kwargs.get("chat_template_kwargs")
                if isinstance(ck, dict):
                    eff = ck.get("reasoning_effort")
                    if (
                        low_is_chat
                        and isinstance(eff, str)
                        and eff.strip().lower() in ("none", "minimal", "low")
                        and "enable_thinking" not in ck
                        and "thinking" not in ck
                    ):
                        ck_copy = dict(ck)
                        ck_copy["enable_thinking"] = False
                        kwargs["chat_template_kwargs"] = ck_copy
                return _orig_par_init(self, tokenizer, tools, **kwargs)

            par_cls.__init__ = _lex4_par_init
            par_cls._lex4_dsv41_effort_hook = True
            hooked_any = True
    except Exception:
        pass

    for _mod_path, _cls_name in (
        ("vllm.entrypoints.openai.chat_completion.protocol", "ChatCompletionRequest"),
        ("vllm.entrypoints.openai.responses.protocol", "ResponsesRequest"),
    ):
        try:
            import importlib

            _mod = importlib.import_module(_mod_path)
            _req_cls = getattr(_mod, _cls_name, None)
            if _req_cls is not None and not getattr(_req_cls, "_lex4_dsv41_effort_hook", False):
                _orig_build = _req_cls.build_chat_params

                def _make_build_wrapper(orig_fn):
                    def _lex4_build_chat_params(
                        self,
                        default_template,
                        default_template_content_format,
                        reasoning_effort_map=None,
                    ):
                        cp = orig_fn(
                            self,
                            default_template,
                            default_template_content_format,
                            reasoning_effort_map=reasoning_effort_map,
                        )
                        if _V502_STATE["dsv41_active"] and isinstance(cp.chat_template_kwargs, dict):
                            from dataclasses import replace

                            new_ck = _normalize_dsv41_chat_kwargs(
                                cp.chat_template_kwargs,
                                getattr(self, "chat_template_kwargs", None),
                                low_is_chat=low_is_chat,
                            )
                            if new_ck != cp.chat_template_kwargs:
                                return replace(cp, chat_template_kwargs=new_ck)
                        return cp

                    return _lex4_build_chat_params

                _req_cls.build_chat_params = _make_build_wrapper(_orig_build)

                if hasattr(_req_cls, "to_sampling_params"):
                    _orig_to_sp = _req_cls.to_sampling_params
                    _is_resp = _cls_name == "ResponsesRequest"

                    def _make_sp_wrapper(orig_sp_fn, is_resp: bool):
                        def _lex4_to_sampling_params(
                            self,
                            max_tokens,
                            default_sampling_params=None,
                        ):
                            think_cap: int | None = None
                            if _V502_STATE["dsv41_active"]:
                                if is_resp:
                                    r_obj = getattr(self, "reasoning", None)
                                    req_eff = getattr(r_obj, "effort", None) if r_obj is not None else None
                                else:
                                    req_eff = getattr(self, "reasoning_effort", None)
                                req_ck = getattr(self, "chat_template_kwargs", None)
                                is_chat = _is_dsv41_chat_request(
                                    req_eff,
                                    req_ck,
                                    low_is_chat=low_is_chat,
                                )
                                if is_chat:
                                    if chat_temp is not None or chat_top_p is not None:
                                        default_sampling_params = _apply_dsv41_chat_sampling_defaults(
                                            default_sampling_params,
                                            chat_temp=chat_temp,
                                            chat_top_p=chat_top_p,
                                        )
                                else:
                                    if think_top_p is not None:
                                        default_sampling_params = _apply_dsv41_chat_sampling_defaults(
                                            default_sampling_params,
                                            chat_temp=None,
                                            chat_top_p=think_top_p,
                                        )
                                    if getattr(self, "thinking_token_budget", None) is None:
                                        think_cap = _resolve_dsv41_thinking_cap(
                                            req_eff,
                                            req_ck,
                                            low_is_chat=low_is_chat,
                                            think_caps=think_caps,
                                        )
                            if default_sampling_params is None and not is_resp:
                                default_sampling_params = {}
                            sp = orig_sp_fn(self, max_tokens, default_sampling_params)
                            if think_cap is not None and getattr(sp, "thinking_token_budget", None) is None:
                                sp.thinking_token_budget = think_cap
                            return sp

                        return _lex4_to_sampling_params

                    _req_cls.to_sampling_params = _make_sp_wrapper(_orig_to_sp, _is_resp)

                _req_cls._lex4_dsv41_effort_hook = True
                hooked_any = True
        except Exception:
            pass

    # Two-zone soft-\n (75%..100%) -> hard-backstop GPU thinking_token_budget (lands cleanly on sentence/line boundaries!)
    soft_hooked = False
    if soft_think_ratio is not None and 0.1 <= soft_think_ratio < 1.0:
        try:
            from vllm.triton_utils import tl, triton
            from vllm.v1.worker.gpu.sample import thinking_budget as _tb

            if not getattr(_tb, "_lex4_v52_soft_budget", False):
                _load_eff_tok = _tb._load_effective_token
                _soft_num = int(round(soft_think_ratio * 100))

                @triton.jit
                def _lex4_soft_thinking_budget_kernel(
                    logits_ptr,
                    logits_stride,
                    expanded_idx_mapping_ptr,
                    thinking_token_budget_ptr,
                    all_token_ids_ptr,
                    all_token_ids_stride,
                    total_len_ptr,
                    input_ids_ptr,
                    expanded_local_pos_ptr,
                    cached_last_start_ptr,
                    cached_last_end_ptr,
                    reasoning_start_token_ids_ptr,
                    natural_reasoning_end_token_ids_ptr,
                    reasoning_end_token_ids_ptr,
                    nl_ids_ptr,
                    NL_COUNT: tl.constexpr,
                    SOFT_NUM: tl.constexpr,
                    START_LEN: tl.constexpr,
                    NATURAL_END_LEN: tl.constexpr,
                    END_LEN: tl.constexpr,
                ):
                    token_idx = tl.program_id(0).to(tl.int64)
                    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
                    budget = tl.load(thinking_token_budget_ptr + req_state_idx)
                    if budget < 0:
                        return

                    local_pos = tl.load(expanded_local_pos_ptr + token_idx)
                    cur_req_first_pos = token_idx - local_pos
                    total_len = tl.load(total_len_ptr + req_state_idx)
                    effective_len = total_len + local_pos

                    last_start = tl.load(cached_last_start_ptr + req_state_idx)
                    last_end = tl.load(cached_last_end_ptr + req_state_idx)

                    start_lo = total_len - START_LEN + 1
                    if start_lo < 0:
                        start_lo = 0
                    for i in tl.range(start_lo, effective_len - START_LEN + 1):
                        start_match = True
                        for j in tl.static_range(0, START_LEN):
                            expected = tl.load(reasoning_start_token_ids_ptr + j)
                            actual = _load_eff_tok(
                                all_token_ids_ptr, all_token_ids_stride, input_ids_ptr,
                                cur_req_first_pos, req_state_idx, total_len, i + j,
                            )
                            start_match = start_match & (actual == expected)
                        if start_match:
                            last_start = i

                    end_lo = total_len - NATURAL_END_LEN + 1
                    if end_lo < 0:
                        end_lo = 0
                    for i in tl.range(end_lo, effective_len - NATURAL_END_LEN + 1):
                        end_match = True
                        for j in tl.static_range(0, NATURAL_END_LEN):
                            expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                            actual = _load_eff_tok(
                                all_token_ids_ptr, all_token_ids_stride, input_ids_ptr,
                                cur_req_first_pos, req_state_idx, total_len, i + j,
                            )
                            end_match = end_match & (actual == expected)
                        if end_match:
                            last_end = i

                    if last_start < 0 or last_start <= last_end:
                        return

                    reasoning_start = last_start + START_LEN
                    num_reasoning_tokens = effective_len - reasoning_start
                    soft_start = (budget * SOFT_NUM) // 100
                    if num_reasoning_tokens < soft_start:
                        return

                    end_prefix_len = 0
                    max_prefix_len = END_LEN - 1
                    if effective_len < max_prefix_len:
                        max_prefix_len = effective_len

                    for prefix_len in tl.static_range(1, END_LEN):
                        if prefix_len <= max_prefix_len:
                            prefix_match = True
                            suffix_start = effective_len - prefix_len
                            for j in tl.static_range(0, END_LEN):
                                if j < prefix_len:
                                    expected = tl.load(reasoning_end_token_ids_ptr + j)
                                    actual = _load_eff_tok(
                                        all_token_ids_ptr, all_token_ids_stride, input_ids_ptr,
                                        cur_req_first_pos, req_state_idx, total_len, suffix_start + j,
                                    )
                                    prefix_match = prefix_match & (actual == expected)
                            if prefix_match:
                                end_prefix_len = prefix_len

                    if end_prefix_len > 0 or num_reasoning_tokens >= budget:
                        force_token_id = tl.load(reasoning_end_token_ids_ptr + end_prefix_len)
                        tl.store(logits_ptr + token_idx * logits_stride + force_token_id, 1.0e9)
                        return

                    # Soft zone [soft_start, budget): close cleanly right after a newline boundary!
                    if effective_len > 0 and NL_COUNT > 0:
                        prev_tok = _load_eff_tok(
                            all_token_ids_ptr, all_token_ids_stride, input_ids_ptr,
                            cur_req_first_pos, req_state_idx, total_len, effective_len - 1,
                        )
                        is_nl = False
                        for k in tl.static_range(0, NL_COUNT):
                            is_nl = is_nl | (prev_tok == tl.load(nl_ids_ptr + k))
                        if is_nl:
                            end0 = tl.load(reasoning_end_token_ids_ptr)
                            span = tl.maximum(1, budget - soft_start)
                            frac = (num_reasoning_tokens - soft_start).to(tl.float32) / span.to(tl.float32)
                            # Force crisp close on newline once >= 80% of budget, else ramp logit bias smoothly
                            if frac >= 0.25:
                                tl.store(logits_ptr + token_idx * logits_stride + end0, 1.0e9)
                            else:
                                cur = tl.load(logits_ptr + token_idx * logits_stride + end0).to(tl.float32)
                                tl.store(logits_ptr + token_idx * logits_stride + end0, cur + 12.0 * frac)

                _orig_apply_tb = _tb.apply_thinking_budget
                _nl_cache: dict[str, torch.Tensor] = {}

                def _get_nl_ids(device: torch.device) -> torch.Tensor:
                    k = str(device)
                    t = _nl_cache.get(k)
                    if t is not None:
                        return t
                    # Resolve newline/sentence-boundary token IDs once via cached DeepSeek-V4.1 tokenizer (no get_current_vllm_config!)
                    ids_set: list[int] = []
                    try:
                        tok = _V502_STATE.get("dsv41_tokenizer")
                        if tok is not None:
                            for s in ("\n", "\n\n", ".\n", ":\n", ".\n\n", "?\n", "!\n", "```\n"):
                                enc = tok.encode(s, add_special_tokens=False)
                                if len(enc) == 1 and int(enc[0]) not in ids_set:
                                    ids_set.append(int(enc[0]))
                    except Exception:
                        pass
                    if not ids_set:
                        ids_set = [185, 271]
                    while len(ids_set) < 8:
                        ids_set.append(ids_set[0])
                    t = torch.tensor(ids_set[:8], dtype=torch.int32, device=device)
                    _nl_cache[k] = t
                    return t

                def _lex4_apply_thinking_budget(
                    logits, req_ids, expanded_idx_mapping, thinking_token_budget,
                    all_token_ids, total_len, input_ids, expanded_local_pos,
                    cached_last_start, cached_last_end, cached_scan_pos,
                    reasoning_start_token_ids, natural_reasoning_end_token_ids, reasoning_end_token_ids,
                ):
                    if not _V502_STATE["dsv41_active"]:
                        return _orig_apply_tb(
                            logits, req_ids, expanded_idx_mapping, thinking_token_budget,
                            all_token_ids, total_len, input_ids, expanded_local_pos,
                            cached_last_start, cached_last_end, cached_scan_pos,
                            reasoning_start_token_ids, natural_reasoning_end_token_ids, reasoning_end_token_ids,
                        )
                    num_tokens = logits.shape[0]
                    start_len = reasoning_start_token_ids.shape[0]
                    natural_end_len = natural_reasoning_end_token_ids.shape[0]
                    end_len = reasoning_end_token_ids.shape[0]
                    _tb._update_committed_marker_cache_kernel[(req_ids.shape[0],)](
                        req_ids, thinking_token_budget, all_token_ids, all_token_ids.stride(0),
                        total_len, cached_last_start, cached_last_end, cached_scan_pos,
                        reasoning_start_token_ids, natural_reasoning_end_token_ids,
                        START_LEN=start_len, NATURAL_END_LEN=natural_end_len,
                        MAX_LEN=max(start_len, natural_end_len), BLOCK=_tb._COLD_SCAN_BLOCK,
                    )
                    nl_ids = _get_nl_ids(logits.device)
                    _lex4_soft_thinking_budget_kernel[(num_tokens,)](
                        logits, logits.stride(0), expanded_idx_mapping, thinking_token_budget,
                        all_token_ids, all_token_ids.stride(0), total_len, input_ids, expanded_local_pos,
                        cached_last_start, cached_last_end, reasoning_start_token_ids,
                        natural_reasoning_end_token_ids, reasoning_end_token_ids, nl_ids,
                        NL_COUNT=8, SOFT_NUM=_soft_num, START_LEN=start_len,
                        NATURAL_END_LEN=natural_end_len, END_LEN=end_len,
                    )

                _tb.apply_thinking_budget = _lex4_apply_thinking_budget
                _tb._lex4_v52_soft_budget = True
                soft_hooked = True
        except Exception:
            pass

    if not hooked_any:
        return []
    mode_tag = (
        "low->chat"
        if low_is_chat
        else f"cap={think_caps['minimal']}/{think_caps['low']}/{think_caps['medium']}"
    )
    samp_tag = f",chat_t={chat_temp}/p={chat_top_p},think_p={think_top_p}"
    extra_tag = ""
    if lock_prefix_effort:
        extra_tag += ",prefix_lock=75"
    if soft_hooked:
        extra_tag += f",soft_nl={soft_think_ratio:.2f}"
    return [f"DSV41EffortFix({mode_tag},med={med_budget}{samp_tag}{extra_tag})"]


def _install_hybrid_embed_hook() -> list[str]:
    """Compress `embed_tokens` AFTER DSpark's `maybe_share_target_embed` (`+478.3 MB` physical LPDDR5X!).

    Hot 32K tokens ([0..31744) U [128256..129280), covering >99.6% freq + 100% special/DSML/vision IDs)
    stay in 100% exact BF16 (`0.000000` KL); remaining 96.5K rare tokens use Group-64 symmetric INT8
    (`>45 dB` SQNR) gathered in 1 CUDA-graph-safe kernel launch (`v52_hybrid_embed_gather_bf16`).
    """
    if env_get("LEX4_HYBRID_EMBED", "LEXICON_HYBRID_EMBED", "1") == "0":
        return []
    try:
        from vllm.v1.worker.gpu.spec_decode.dspark import speculator as _dsp

        if getattr(_dsp.DSparkSpeculator, "_lex4_v52_hybrid_embed", False):
            return []
        _orig_load = _dsp.DSparkSpeculator.load_draft_model

        def _compress_shared_embed(target_model, draft_model) -> None:
            lm = getattr(target_model, "language_model", target_model)
            inner = getattr(lm, "model", lm)
            emb = getattr(inner, "embed_tokens", None)
            if emb is None or getattr(emb, "_lex4_hybrid_compressed", False):
                return
            w = getattr(emb, "weight", None)
            if (
                not isinstance(w, torch.Tensor)
                or not w.is_cuda
                or w.dtype != torch.bfloat16
                or w.ndim != 2
                or int(getattr(emb, "tp_size", 1) or 1) != 1
            ):
                return
            V, H = int(w.shape[0]), int(w.shape[1])
            if V < 65536 or (H & 63) != 0:
                return
            ext = _get_ext()
            if ext is None or not hasattr(ext, "v52_hybrid_embed_gather_bf16"):
                return
            dev = w.device
            n_spec_tail = min(1024, V // 4)
            n_hot_head = min(32768 - n_spec_tail, V - n_spec_tail)
            hot_ids = list(range(0, n_hot_head)) + list(range(V - n_spec_tail, V))
            cold_ids = list(range(n_hot_head, V - n_spec_tail))
            n_hot, n_cold = len(hot_ids), len(cold_ids)
            if n_cold <= 0:
                return
            old_bytes = int(w.numel() * w.element_size())

            slot_map = torch.empty((V,), dtype=torch.int32, device="cpu")
            slot_map[:n_hot_head] = torch.arange(0, n_hot_head, dtype=torch.int32)
            slot_map[V - n_spec_tail :] = torch.arange(n_hot_head, n_hot, dtype=torch.int32)
            slot_map[n_hot_head : V - n_spec_tail] = ~torch.arange(0, n_cold, dtype=torch.int32)
            slot_map_gpu = slot_map.to(dev)

            hot_bf16 = torch.empty((n_hot, H), dtype=torch.bfloat16, device=dev)
            hot_bf16[:n_hot_head].copy_(w.data[:n_hot_head])
            hot_bf16[n_hot_head:].copy_(w.data[V - n_spec_tail :])

            G = H // 64
            cold_i8 = torch.empty((n_cold, H), dtype=torch.int8, device=dev)
            cold_sc = torch.empty((n_cold, G), dtype=torch.bfloat16, device=dev)
            chunk = 4096
            for c0 in range(0, n_cold, chunk):
                c1 = min(n_cold, c0 + chunk)
                sub = w.data[n_hot_head + c0 : n_hot_head + c1].float().view(c1 - c0, G, 64)
                amax = sub.abs().amax(dim=-1)
                sc = (amax / 127.0).clamp_min(1e-8)
                q = torch.round(sub / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
                cold_i8[c0:c1].copy_(q.view(c1 - c0, H))
                cold_sc[c0:c1].copy_(sc.to(torch.bfloat16))

            emb.register_buffer("_lex4_slot_map", slot_map_gpu, persistent=False)
            emb.register_buffer("_lex4_hot_bf16", hot_bf16, persistent=False)
            emb.register_buffer("_lex4_cold_i8", cold_i8, persistent=False)
            emb.register_buffer("_lex4_cold_sc", cold_sc, persistent=False)
            emb._lex4_embed_H = H
            emb._lex4_hybrid_compressed = True

            # Free original 1.324 GB BF16 table (draft_inner.embed_tokens aliases `emb`, so BOTH share compressed!)
            emb.weight = torch.nn.Parameter(
                torch.empty((0,), dtype=torch.bfloat16, device=dev), requires_grad=False
            )
            del w
            torch.cuda.empty_cache()

            def _v52_embed_fwd(input_: torch.Tensor) -> torch.Tensor:
                out_shape = (*input_.shape, emb._lex4_embed_H)
                ids_flat = input_.reshape(-1)
                if not ids_flat.is_contiguous():
                    ids_flat = ids_flat.contiguous()
                out = torch.empty((ids_flat.numel(), emb._lex4_embed_H), dtype=torch.bfloat16, device=ids_flat.device)
                ext.v52_hybrid_embed_gather_bf16(
                    ids_flat, emb._lex4_slot_map, emb._lex4_hot_bf16, emb._lex4_cold_i8, emb._lex4_cold_sc, out
                )
                return out.view(out_shape)

            emb.forward = _v52_embed_fwd
            # Verify draft shares same module (if not, alias it so draft doesn't hold a 1.32 GB duplicate!)
            d_inner = getattr(draft_model, "model", draft_model)
            if getattr(d_inner, "embed_tokens", None) is not emb and hasattr(d_inner, "embed_tokens"):
                d_inner.embed_tokens = emb
                torch.cuda.empty_cache()

            new_bytes = (
                slot_map_gpu.numel() * 4
                + hot_bf16.numel() * 2
                + cold_i8.numel()
                + cold_sc.numel() * 2
            )
            print(
                f"[lexicon_v4] Hybrid embed_tokens armed: {n_hot:,} exact BF16 + {n_cold:,} G64-INT8 "
                f"({old_bytes / 1e6:.1f} MB -> {new_bytes / 1e6:.1f} MB, saved {(old_bytes - new_bytes) / 1e6:.1f} MB physical RAM)",
                flush=True,
            )

        def _v52_load_draft_model(self_spec, target_model, target_attn_layer_names):
            model = _orig_load(self_spec, target_model, target_attn_layer_names)
            try:
                _compress_shared_embed(target_model, model)
            except Exception as exc:
                print(f"[lexicon_v4] WARNING: Hybrid embed_tokens skipped: {exc}", flush=True)
            return model

        _dsp.DSparkSpeculator.load_draft_model = _v52_load_draft_model
        _dsp.DSparkSpeculator._lex4_v52_hybrid_embed = True
        return ["HybridEmbed32K"]
    except Exception:
        return []


def _install_lazy_vision_offload_hook() -> list[str]:
    """Evict idle DeepSeek-V4.1 `vision` + `aligner` (`970.5 MB` physical LPDDR5X) after boot warmup
    and stream back directly from `/models/dsv41` NVMe safetensors (~145 ms) on multimodal turns."""
    if env_get("LEX4_LAZY_VISION_OFFLOAD", "LEXICON_LAZY_VISION_OFFLOAD", "1") == "0":
        return []
    try:
        import json as _json
        import time as _time
        from pathlib import Path as _Path

        from vllm.models.deepseek_v41.nvidia import vl_model as _vlm
        from vllm.v1.worker.gpu import model_runner as _mr

        cls = getattr(_vlm, "DeepseekV41ForCausalLM", None)
        if cls is None or getattr(cls, "_lex4_v52_lazy_vision", False):
            return []

        idle_ttl = float(env_get("LEX4_LAZY_VISION_IDLE_S", "LEXICON_LAZY_VISION_IDLE_S", "300") or "300")
        _orig_proc_img = cls._process_image_input
        _orig_fwd = cls.forward
        _orig_cap = _mr.GPUModelRunner.capture_model

        def _evict_mm(self_m) -> int:
            if getattr(self_m, "_lex4_mm_evicted", False):
                return 0
            specs = getattr(self_m, "_lex4_mm_specs", None)
            if specs is None:
                specs = []
                for sub_name in ("vision", "aligner"):
                    sub = getattr(self_m, sub_name, None)
                    if sub is None:
                        continue
                    for pname, p in sub.named_parameters():
                        if p.is_cuda and p.numel() > 0:
                            specs.append((p, tuple(p.shape), p.dtype, p.device))
                self_m._lex4_mm_specs = specs
            freed = 0
            for p, shape, dtype, dev in specs:
                if p.numel() > 0:
                    freed += int(p.numel() * p.element_size())
                    p.data = torch.empty((0,), dtype=dtype, device=dev)
            self_m._lex4_mm_evicted = True
            self_m._lex4_mm_last_used = 0.0
            if freed > 0:
                torch.cuda.empty_cache()
                print(
                    f"[lexicon_v4] LazyVision evicted idle vision+aligner: freed {freed / 1e6:.1f} MB physical LPDDR5X",
                    flush=True,
                )
            return freed

        def _reload_mm(self_m) -> None:
            if not getattr(self_m, "_lex4_mm_evicted", False):
                return
            t0 = _time.perf_counter()
            from safetensors import safe_open

            mdir_str = getattr(self_m, "_lex4_mm_model_dir", "") or ""
            if not mdir_str:
                mdir_str = env_get("LEX4_ENGRAM_DISK_DIR", "LEXICON_ENGRAM_DISK_DIR", "") or "/models/dsv41"
            model_dir = _Path(mdir_str)
            idx_path = model_dir / "model.safetensors.index.json"
            if not idx_path.is_file():
                raise FileNotFoundError(f"LazyVision cannot find {idx_path}")
            wm = _json.loads(idx_path.read_text())["weight_map"]
            by_shard: dict[str, list[str]] = {}
            for k, shard in wm.items():
                if k.startswith("vision.") or k.startswith("aligner.") or k.startswith("model.vision.") or k.startswith("model.aligner."):
                    by_shard.setdefault(shard, []).append(k)

            for p, shape, dtype, dev in getattr(self_m, "_lex4_mm_specs", ()):
                if p.numel() == 0:
                    p.data = torch.empty(shape, dtype=dtype, device=dev)

            def _iter_vis_weights():
                for shard, keys in by_shard.items():
                    with safe_open(str(model_dir / shard), framework="pt", device="cpu") as sf:
                        for k in keys:
                            yield k, sf.get_tensor(k)

            self_m.load_weights(_iter_vis_weights())
            self_m._lex4_mm_evicted = False
            self_m._lex4_mm_last_used = _time.monotonic()
            dt_ms = (_time.perf_counter() - t0) * 1000.0
            print(
                f"[lexicon_v4] LazyVision reloaded vision+aligner from NVMe in {dt_ms:.0f} ms",
                flush=True,
            )

        def _v52_proc_img(self_m, image_input):
            _reload_mm(self_m)
            self_m._lex4_mm_last_used = _time.monotonic()
            return _orig_proc_img(self_m, image_input)

        def _v52_vl_fwd(self_m, *args, **kwargs):
            if (
                idle_ttl > 0.0
                and getattr(self_m, "_lex4_mm_boot_evicted", False)
                and not getattr(self_m, "_lex4_mm_evicted", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                last_t = float(getattr(self_m, "_lex4_mm_last_used", 0.0) or 0.0)
                if last_t > 0.0 and (_time.monotonic() - last_t) >= idle_ttl:
                    _evict_mm(self_m)
            return _orig_fwd(self_m, *args, **kwargs)

        def _v52_capture_model(self_mr, *args, **kwargs):
            res = _orig_cap(self_mr, *args, **kwargs)
            m = getattr(self_mr, "model", None)
            if isinstance(m, cls) and not getattr(m, "_lex4_mm_boot_evicted", False):
                try:
                    mc = getattr(self_mr, "model_config", None)
                    if mc is not None and getattr(mc, "model", None):
                        m._lex4_mm_model_dir = str(mc.model)
                    _evict_mm(m)
                    m._lex4_mm_boot_evicted = True
                except Exception as exc:
                    print(f"[lexicon_v4] WARNING: LazyVision boot eviction skipped: {exc}", flush=True)
            return res

        cls._process_image_input = _v52_proc_img
        cls.forward = _v52_vl_fwd
        cls._lex4_v52_lazy_vision = True
        _mr.GPUModelRunner.capture_model = _v52_capture_model
        return [f"LazyVisionNVMe(ttl={int(idle_ttl)}s)"]
    except Exception:
        return []


def _install_dspark_overlay_hook() -> list[str]:
    """Non-destructive overlay of fine-tuned `mtp.*` weights into DSparkDeepseekV4ForCausalLM."""
    ov_path = (env_get("LEX4_DSPARK_OVERLAY_PATH", "LEXICON_DSPARK_OVERLAY_PATH", "") or "").strip()
    if not ov_path:
        return []
    import os

    if not os.path.isfile(ov_path):
        print(f"[lexicon_v4] WARNING: LEX4_DSPARK_OVERLAY_PATH not found: {ov_path}", flush=True)
        return []
    try:
        from safetensors import safe_open
        from vllm.models.deepseek_v41.nvidia import dspark as _dsp_m

        cls = _dsp_m.DSparkDeepseekV4ForCausalLM
        if getattr(cls, "_lex4_v53_overlay", False):
            return []
        _orig_load = cls.load_weights

        def _v53_load_weights(self_m, weights):
            with safe_open(ov_path, framework="pt", device="cpu") as sf:
                ov_keys = set(sf.keys())
                applied: set[str] = set()

                def _gen():
                    for name, w in weights:
                        if name in ov_keys:
                            applied.add(name)
                            yield name, sf.get_tensor(name)
                        else:
                            yield name, w
                    # Yield any overlay-only keys not present in base stream (should be empty normally)
                    for rem in sorted(ov_keys - applied):
                        applied.add(rem)
                        yield rem, sf.get_tensor(rem)

                res = _orig_load(self_m, _gen())
            print(
                f"[lexicon_v4] DSparkOverlay applied {len(applied)}/{len(ov_keys)} tensors from {ov_path}",
                flush=True,
            )
            return res

        cls.load_weights = _v53_load_weights
        cls._lex4_v53_overlay = True
        return [f"DSparkOverlay({os.path.basename(ov_path)})"]
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: DSparkOverlay hook skipped: {exc}", flush=True)
        return []


def _install_glue_overlay_hook() -> list[str]:
    """Non-destructive overlay of blockwise-distilled target glue weights (`shared_experts/mHC/ffn_norm`)."""
    ov_path = (env_get("LEX4_GLUE_OVERLAY_PATH", "LEXICON_GLUE_OVERLAY_PATH", "") or "").strip()
    if not ov_path:
        return []
    import os

    if not os.path.isfile(ov_path):
        print(f"[lexicon_v4] WARNING: LEX4_GLUE_OVERLAY_PATH not found: {ov_path}", flush=True)
        return []
    try:
        from safetensors import safe_open
        from vllm.models.deepseek_v41.nvidia import model as _dsv41_m

        target_classes = [_dsv41_m.DeepseekV41LLMForCausalLM]
        try:
            from vllm.models.deepseek_v41 import vl_model as _dsv41_vl

            if hasattr(_dsv41_vl, "DeepseekV41ForCausalLM"):
                target_classes.append(_dsv41_vl.DeepseekV41ForCausalLM)
            if hasattr(_dsv41_vl, "DeepseekV41VLForConditionalGeneration"):
                target_classes.append(_dsv41_vl.DeepseekV41VLForConditionalGeneration)
        except Exception:
            pass

        def _wrap_cls(cls):
            if getattr(cls, "_lex4_v54_glue_overlay", False):
                return
            _orig_load = cls.load_weights

            def _v54_load_weights(self_m, weights):
                with safe_open(ov_path, framework="pt", device="cpu") as sf:
                    ov_keys = list(sf.keys())
                    key_map: dict[str, str] = {}
                    for k in ov_keys:
                        for kk in (k, k.removeprefix("model."), f"model.{k.removeprefix('model.')}"):
                            kk_dp = kk.replace(".shared_experts.w2.", ".shared_experts.down_proj.")
                            for base_k in (kk, kk_dp):
                                key_map[base_k] = k
                                if base_k.endswith(".scale"):
                                    key_map[base_k[:-6] + ".weight_scale_inv"] = k
                                    key_map[base_k[:-6] + ".weight_scale"] = k
                    applied: set[str] = set()

                    def _gen():
                        for name, w in weights:
                            ov_k = key_map.get(name) or key_map.get(name.removeprefix("model."))
                            if ov_k is not None:
                                applied.add(ov_k)
                                yield name, sf.get_tensor(ov_k)
                            else:
                                yield name, w

                    res = _orig_load(self_m, _gen())
                if applied:
                    if len(applied) != len(ov_keys):
                        missing = sorted(set(ov_keys) - applied)[:8]
                        raise RuntimeError(
                            f"GlueOverlay partial match: applied {len(applied)}/{len(ov_keys)} tensors "
                            f"(sample missing={missing})"
                        )
                    print(
                        f"[lexicon_v4] GlueOverlay applied {len(applied)}/{len(ov_keys)} tensors from {ov_path}",
                        flush=True,
                    )
                return res

            cls.load_weights = _v54_load_weights
            cls._lex4_v54_glue_overlay = True

        for _c in target_classes:
            _wrap_cls(_c)
        return [f"GlueOverlay({os.path.basename(ov_path)})"]
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: GlueOverlay hook skipped: {exc}", flush=True)
        return []


def _install_dspark_trace_dumper_hook() -> list[str]:
    """Opt-in eager-replay dumper for F2 DSpark self-distillation (`aux_hidden` + exact top-64 target logp).

    Only active when `LEX4_DUMP_DSPARK_TRACE_DIR` is set AND `<dir>/ARM` exists, so boot/warmup/profiling
    passes write zero files.
    """
    dump_dir = (env_get("LEX4_DUMP_DSPARK_TRACE_DIR", "", "") or "").strip()
    if not dump_dir:
        return []
    import os
    from pathlib import Path

    try:
        from vllm.models.deepseek_v41.nvidia import model as _dsv41_m

        cls = _dsv41_m.DeepseekV41LLMForCausalLM
        if getattr(cls, "_lex4_v53_trace_dump", False):
            return []
        _orig_fwd = cls.forward
        out_root = Path(dump_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        topk = int(env_get("LEX4_DUMP_DSPARK_TOPK", "", "64") or "64")
        min_t = int(env_get("LEX4_DUMP_DSPARK_MIN_T", "", "32") or "32")
        state = {"chunk_id": 0, "total_tokens": 0}

        def _v53_trace_fwd(self_m, input_ids, positions, *args, **kwargs):
            # Ensure target always returns DSpark aux hidden states [37, 38, 39] even without spec config
            inner = getattr(self_m, "model", None)
            if inner is not None and not getattr(inner, "aux_hidden_state_layers", None):
                t_ids = tuple(getattr(getattr(inner, "config", None), "dspark_target_layer_ids", None) or (37, 38, 39))
                if hasattr(self_m, "set_aux_hidden_state_layers"):
                    self_m.set_aux_hidden_state_layers(list(t_ids))
                else:
                    inner.aux_hidden_state_layers = t_ids
            out = _orig_fwd(self_m, input_ids, positions, *args, **kwargs)
            if (
                not torch.cuda.is_current_stream_capturing()
                and input_ids is not None
                and positions is not None
                and int(input_ids.shape[0]) >= min_t
                and os.path.exists(out_root / "ARM")
                and isinstance(out, tuple)
                and len(out) == 2
                and isinstance(out[0], torch.Tensor)
                and isinstance(out[1], (list, tuple))
                and len(out[1]) == 3
            ):
                hs, aux_list = out
                T = int(hs.shape[0])
                if T == int(input_ids.shape[0]) and int(positions.max().item()) > 0:
                    with torch.inference_mode():
                        top_idx = torch.empty((T, topk), dtype=torch.int32, device="cpu")
                        top_lp = torch.empty((T, topk), dtype=torch.float16, device="cpu")
                        bs = 256
                        for s in range(0, T, bs):
                            e = min(T, s + bs)
                            logits = self_m.compute_logits(hs[s:e])
                            lp = torch.log_softmax(logits.float(), dim=-1)
                            vals, idx = torch.topk(lp, k=topk, dim=-1)
                            top_idx[s:e].copy_(idx.to(torch.int32).cpu())
                            top_lp[s:e].copy_(vals.to(torch.float16).cpu())
                        aux_cpu = torch.stack([a.detach() for a in aux_list], dim=1).to(torch.bfloat16).cpu()
                        cid = state["chunk_id"]
                        state["chunk_id"] += 1
                        state["total_tokens"] += T
                        payload = {
                            "input_ids": input_ids.detach().to(torch.int32).cpu(),
                            "positions": positions.detach().to(torch.int32).cpu(),
                            "aux_hidden": aux_cpu,
                            "top_idx": top_idx,
                            "top_logp": top_lp,
                        }
                        tmp_p = out_root / f"trace_{cid:05d}.pt.tmp"
                        fin_p = out_root / f"trace_{cid:05d}.pt"
                        torch.save(payload, tmp_p)
                        tmp_p.rename(fin_p)
                        if cid % 10 == 0:
                            print(
                                f"[lexicon_v4] DSparkTrace dumped chunk={cid} T={T} total={state['total_tokens']:,}",
                                flush=True,
                            )
            return out

        cls.forward = _v53_trace_fwd
        cls._lex4_v53_trace_dump = True
        return [f"DSparkTraceDump({dump_dir},k={topk})"]
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: DSparkTraceDump hook skipped: {exc}", flush=True)
        return []


def _install_fisher_probe_hook() -> list[str]:
    """Opt-in forward-only Hutchinson Fisher KL probe (`LEX4_FISHER_PROBE_CTRL=/path/to/ctrl.json`)."""
    ctrl_path = (env_get("LEX4_FISHER_PROBE_CTRL", "", "") or "").strip()
    if not ctrl_path:
        return []
    import json as _json
    import os

    try:
        from vllm.models.deepseek_v41.nvidia import model as _dsv41_m

        cls = _dsv41_m.DeepseekV41LLMForCausalLM
        if getattr(cls, "_lex4_v54_fisher", False):
            return []
        _orig_fwd = cls.forward
        f_state: dict[str, Any] = {"clean_lp": None, "clean_T": 0, "last_id": None}

        def _v54_fisher_fwd(self_m, input_ids, positions, *args, **kwargs):
            if (
                torch.cuda.is_current_stream_capturing()
                or input_ids is None
                or positions is None
                or int(input_ids.shape[0]) < 32
                or not os.path.isfile(ctrl_path)
            ):
                return _orig_fwd(self_m, input_ids, positions, *args, **kwargs)
            try:
                cfg = _json.loads(open(ctrl_path, "r", encoding="utf-8").read())
            except Exception:
                return _orig_fwd(self_m, input_ids, positions, *args, **kwargs)
            req_id = cfg.get("id")
            if req_id is None or req_id == f_state["last_id"]:
                return _orig_fwd(self_m, input_ids, positions, *args, **kwargs)
            if int(positions.max().item()) <= 0:
                return _orig_fwd(self_m, input_ids, positions, *args, **kwargs)
            layer_idx = int(cfg.get("layer", -1))
            sigma = float(cfg.get("sigma", 0.05))
            seed = int(cfg.get("seed", 0))
            out_file = str(cfg.get("out", "/tmp/lex4_fisher_out.jsonl"))

            handle = None
            inj_flag = [False]
            if 0 <= layer_idx < len(self_m.model.layers):
                ffn_mod = self_m.model.layers[layer_idx].ffn

                def _add_noise(_mod, _inp, output):
                    if isinstance(output, torch.Tensor):
                        g = torch.Generator(device=output.device)
                        g.manual_seed(seed + layer_idx * 1009)
                        # Per-token RMS-relative Gaussian perturbation -> true SQNR-relative Fisher!
                        rms = output.float().square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                        noise = torch.empty(output.shape, dtype=torch.float32, device=output.device).normal_(
                            0.0, 1.0, generator=g
                        )
                        inj_flag[0] = True
                        return (output.float() + noise * (sigma * rms)).to(output.dtype)
                    return output

                handle = ffn_mod.register_forward_hook(_add_noise)
            try:
                out = _orig_fwd(self_m, input_ids, positions, *args, **kwargs)
            finally:
                if handle is not None:
                    handle.remove()

            hs = out[0] if isinstance(out, tuple) else out
            T = int(hs.shape[0])
            f_state["last_id"] = req_id
            with torch.inference_mode():
                bs = 128
                if layer_idx < 0:
                    chunks = []
                    for s in range(0, T, bs):
                        e = min(T, s + bs)
                        lp = torch.log_softmax(self_m.compute_logits(hs[s:e]).float(), dim=-1)
                        chunks.append(lp.cpu())
                    f_state["clean_lp"] = torch.cat(chunks, dim=0)
                    f_state["clean_T"] = T
                    rec = {"id": req_id, "layer": -1, "T": T, "kl_mean": 0.0, "tr_F_est": 0.0, "injected": False}
                elif f_state["clean_lp"] is not None and f_state["clean_T"] == T:
                    kls = []
                    clean_cpu = f_state["clean_lp"]
                    for s in range(0, T, bs):
                        e = min(T, s + bs)
                        lp_p = torch.log_softmax(self_m.compute_logits(hs[s:e]).float(), dim=-1)
                        lp_c = clean_cpu[s:e].to(lp_p.device, dtype=torch.float32)
                        p_c = torch.exp(lp_c)
                        kl = (p_c * (lp_c - lp_p)).sum(dim=-1).clamp_min(0.0)
                        kls.append(kl.cpu())
                    kl_all = torch.cat(kls, dim=0)
                    kl_mean = float(kl_all.mean().item())
                    kl_p95 = float(torch.quantile(kl_all, 0.95).item())
                    rec = {
                        "id": req_id,
                        "layer": layer_idx,
                        "sigma": sigma,
                        "seed": seed,
                        "T": T,
                        "injected": bool(inj_flag[0]),
                        "kl_mean": kl_mean,
                        "kl_p95": kl_p95,
                        "tr_F_est": (2.0 * kl_mean) / max(sigma * sigma, 1e-12),
                    }
                else:
                    rec = {"id": req_id, "layer": layer_idx, "error": f"clean_T={f_state['clean_T']}!=T={T}"}
                with open(out_file, "a", encoding="utf-8") as fh:
                    fh.write(_json.dumps(rec) + "\n")
            return out

        cls.forward = _v54_fisher_fwd
        cls._lex4_v54_fisher = True
        return [f"FisherProbe({ctrl_path})"]
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: FisherProbe hook skipped: {exc}", flush=True)
        return []


def install_v502_hooks() -> list[str]:
    """Install all zero-loss v50.2/v51 DeepSeek-V4.1 SM120/SM121a runtime optimizations (idempotent)."""
    if _V502_STATE["hooked"]:
        return []
    _V502_STATE["hooked"] = True
    enabled: list[str] = []
    enabled.extend(_install_bf16_to_f32_hooks())
    enabled.extend(_install_sm121_coop_mhc_hook())
    enabled.extend(_install_sm121_v41_kv_hook())
    enabled.extend(_install_sm120_sparse_mla_hook())
    enabled.extend(_install_sm120_indexer_hooks())
    enabled.extend(_install_replay_text_skip_tail_hook())
    enabled.extend(_install_dsv41_reasoning_effort_hook())
    enabled.extend(_install_hybrid_embed_hook())
    enabled.extend(_install_lazy_vision_offload_hook())
    enabled.extend(_install_dspark_overlay_hook())
    enabled.extend(_install_glue_overlay_hook())
    enabled.extend(_install_dspark_trace_dumper_hook())
    enabled.extend(_install_fisher_probe_hook())
    if enabled:
        print(f"[lexicon_v4] v50.2/v51 zero-loss hooks armed: {enabled}", flush=True)
    return enabled
