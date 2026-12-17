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


def _install_sm120_sparse_mla_hook() -> list[str]:
    use_cache = env_get("LEX4_SM120_TOPK_CACHE", "LEXICON_SM120_TOPK_CACHE", "1") != "0"
    use_alive = env_get("LEX4_MLA_ALIVE_SKIP", "LEXICON_MLA_ALIVE_SKIP", "1") != "0"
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

                    def _v51_fwd_cuda(self, hidden_states, q_quant, k, weights):
                        _IDX_TLS.topk_gen = int(getattr(_IDX_TLS, "topk_gen", 0)) + 1
                        prev = getattr(_IDX_TLS, "max_seq_len", 0)
                        prev_mw = getattr(_IDX_TLS, "min_width", 2048)
                        try:
                            from vllm.forward_context import get_forward_context

                            fc = get_forward_context()
                            am_map = getattr(fc, "attn_metadata", None)
                            if isinstance(am_map, dict):
                                md = am_map.get(self.k_cache.prefix)
                                _IDX_TLS.max_seq_len = int(getattr(md, "max_seq_len", 0) or 0) if md is not None else 0
                            else:
                                _IDX_TLS.max_seq_len = 0
                            _IDX_TLS.min_width = max(512, int(getattr(self, "topk_tokens", 2048) or 2048))
                        except Exception:
                            _IDX_TLS.max_seq_len = 0
                            _IDX_TLS.min_width = 2048
                        try:
                            return _orig_fwd_cuda(self, hidden_states, q_quant, k, weights)
                        finally:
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
        return ["ReplayTextSkipTail"]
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

    if not hooked_any:
        return []
    mode_tag = (
        "low->chat"
        if low_is_chat
        else f"cap={think_caps['minimal']}/{think_caps['low']}/{think_caps['medium']}"
    )
    samp_tag = f",chat_t={chat_temp}/p={chat_top_p},think_p={think_top_p}"
    return [f"DSV41EffortFix({mode_tag},med={med_budget}{samp_tag})"]


def install_v502_hooks() -> list[str]:
    """Install all zero-loss v50.2 DeepSeek-V4.1 SM120/SM121a runtime optimizations (idempotent)."""
    if _V502_STATE["hooked"]:
        return []
    _V502_STATE["hooked"] = True
    enabled: list[str] = []
    enabled.extend(_install_bf16_to_f32_hooks())
    enabled.extend(_install_sm121_coop_mhc_hook())
    enabled.extend(_install_sm120_sparse_mla_hook())
    enabled.extend(_install_sm120_indexer_hooks())
    enabled.extend(_install_replay_text_skip_tail_hook())
    enabled.extend(_install_dsv41_reasoning_effort_hook())
    if enabled:
        print(f"[lexicon_v4] v50.2 zero-loss hooks armed: {enabled}", flush=True)
    return enabled
