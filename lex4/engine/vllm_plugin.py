"""Lexicon v4 — Universal vLLM General Plugin (100% Model-Agnostic, Zero b12x Dependency).

Serves any `.lex4` MoE checkpoint (GLM, DeepSeek-V3/R1, Qwen3-MoE, Llama-4, Mixtral, OLMoE) on
Blackwell SM121a/SM100 GPUs with:
  - Direct `.lex4` -> GPU 5-tier loading (~15s for 320B, zero startup autotuning!)
  - Unified 1-launch ALL-5-tiers Decode GEMV (T <= 4) + Zero-Sync GPU Task Builder & Direct PTX
    `mma.m16n8k32` (T >= 5) -> 100% CUDA-Graph-Capturable + MTP Speculative Decoding compatible!
  - Native TP=1/2/4/8 sharding from one single `.lex4` checkpoint!
  - Preserves all non-MoE quantization methods (ModelOpt mixed-precision, FP8, or BF16) untouched.

Activation: set `LEXICON_V4=1` (or leave unset and it auto-activates if `lex4-manifest.json` is
present in the model directory; set `LEXICON_V4=0` to force-disable).
"""
from __future__ import annotations

import ctypes
import gc
import os
import re
import time
from pathlib import Path
from typing import Any

import torch

from ._env import env_get, env_opt


def _trim_host_memory(empty_cuda: bool = False) -> None:
    """Return freed Python/glibc heap pages to OS (essential on unified-memory DGX Spark!)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    if empty_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()


_STATE: dict[str, Any] = {
    "workspaces": {},
    "loaded_layers": 0,
    "load_t0": None,
    "total_bytes": 0,
    "resident_bytes": 0,
    "pager": None,
    "pager_hooked": False,
    "mode_hooked": False,
    "req_modes": {},
    "first_layer": None,
    "last_layer": None,
    "paged_routers": [],
    "all_routers": [],
}


def _install_live_mode_hooks(pager) -> None:
    """Install zero-overhead per-request `fast | balanced | exact` hooks on vLLM V1 GPUModelRunner.

    - Reads `sampling_params.extra_args["lexicon_mode"]` (passed natively via OpenAI `vllm_xargs`).
    - Keeps 100% FULL CUDA graphs on `fast` and `balanced` (`~0.2 us` Python dict check per step).
    - Forces `need_eager=True` ONLY on the target `ModelCudaGraphManager` on steps where at least
      one active request asks for `exact`, so synchronous exact miss-fetch runs cleanly without
      touching DFlash2 draft graphs or adding duplicate CUDA graph VRAM!
    """
    if _STATE["mode_hooked"]:
        return
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as _cgu
        from vllm.v1.worker.gpu import model_runner as _mr
        from .pager import combine_lexicon_modes, normalize_lexicon_mode
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: could not install live mode hooks: {exc}", flush=True)
        return

    _orig_add_reqs = _mr.GPUModelRunner.add_requests
    _orig_fin_reqs = _mr.GPUModelRunner.finish_requests
    _orig_exec = _mr.GPUModelRunner.execute_model
    _orig_dispatch_cg = _mr.dispatch_cg_and_sync_dp

    def _extract_req_mode(new_req, default_m: str) -> str:
        sp = getattr(new_req, "sampling_params", None)
        xargs = getattr(sp, "extra_args", None) if sp is not None else None
        raw_m = None
        if isinstance(xargs, dict):
            raw_m = xargs.get("lex4_mode")
            if raw_m is None:
                raw_m = xargs.get("lexicon_mode")
        return normalize_lexicon_mode(raw_m, default=default_m)

    def _v4_add_requests(self_mr, scheduler_output, *args, **kwargs):
        pg = _STATE.get("pager")
        default_m = pg.default_mode if pg is not None else "balanced"
        req_modes = _STATE["req_modes"]
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
            req_modes[new_req.req_id] = _extract_req_mode(new_req, default_m)
        return _orig_add_reqs(self_mr, scheduler_output, *args, **kwargs)

    def _v4_finish_requests(self_mr, scheduler_output, *args, **kwargs):
        req_modes = _STATE["req_modes"]
        any_fin = False
        for rid in getattr(scheduler_output, "finished_req_ids", ()) or ():
            req_modes.pop(rid, None)
            any_fin = True
        for rid in getattr(scheduler_output, "preempted_req_ids", ()) or ():
            req_modes.pop(rid, None)
            any_fin = True
        res = _orig_fin_reqs(self_mr, scheduler_output, *args, **kwargs)
        if any_fin:
            pg = _STATE.get("pager")
            if pg is not None:
                pg.maybe_write_stats_file(force=True)
        return res

    def _v4_execute_model(self_mr, scheduler_output, *args, **kwargs):
        pg = _STATE.get("pager")
        if pg is None:
            return _orig_exec(self_mr, scheduler_output, *args, **kwargs)
        dummy_run = bool(kwargs.get("dummy_run", args[1] if len(args) >= 2 else False))
        if dummy_run or getattr(scheduler_output, "total_num_scheduled_tokens", 0) == 0:
            # Keep dummy/warmup runs off NVMe so startup never triggers bogus background reads!
            pg.set_step_mode("fast", record_step=False)
            return _orig_exec(self_mr, scheduler_output, *args, **kwargs)

        req_modes = _STATE["req_modes"]
        new_modes: dict[str, str] = {}
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
            new_modes[new_req.req_id] = _extract_req_mode(new_req, pg.default_mode)
        sched_toks = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        active_modes = [
            new_modes[rid] if rid in new_modes else req_modes.get(rid, pg.default_mode)
            for rid in sched_toks.keys()
        ]
        step_m = combine_lexicon_modes(active_modes, default=pg.default_mode)
        pg.set_step_mode(step_m, record_step=True)
        try:
            return _orig_exec(self_mr, scheduler_output, *args, **kwargs)
        finally:
            if pg.step_mode == "exact":
                pg.set_step_mode("balanced", record_step=False)

    def _v4_dispatch_cg(cudagraph_manager, *args, **kwargs):
        pg = _STATE.get("pager")
        if (
            pg is not None
            and pg.step_mode == "exact"
            and isinstance(cudagraph_manager, _cgu.ModelCudaGraphManager)
        ):
            if len(args) >= 7:
                args = list(args)
                args[6] = True
                args = tuple(args)
            else:
                kwargs["need_eager"] = True
        return _orig_dispatch_cg(cudagraph_manager, *args, **kwargs)

    _mr.GPUModelRunner.add_requests = _v4_add_requests
    _mr.GPUModelRunner.finish_requests = _v4_finish_requests
    _mr.GPUModelRunner.execute_model = _v4_execute_model
    _mr.dispatch_cg_and_sync_dp = _v4_dispatch_cg

    # Optional speculative draft depth cap on `exact` steps (`-1` lets `adapt_gear` dynamically choose
    # d=2 on chat and d=7 on high-acceptance coding/math — empirically fastest across workloads! Set
    # `LEXICON_V4_EXACT_SPEC_TOKENS=2` or per-request `vllm_xargs.lexicon_exact_spec_tokens` to override).
    exact_spec_default = int(env_get("LEX4_EXACT_SPEC_TOKENS", "LEXICON_V4_EXACT_SPEC_TOKENS", "-1"))
    try:
        from vllm.v1.core.sched import scheduler as _sched_mod

        if not getattr(_sched_mod.Scheduler, "_lexicon_v4_exact_spec_hook", False):
            _orig_upd_after = _sched_mod.Scheduler._update_after_schedule

            def _v4_update_after_schedule(self_sched, scheduler_output, *args, **kwargs):
                pg = _STATE.get("pager")
                if pg is not None and getattr(self_sched, "num_spec_tokens", 0) > 0:
                    sched_toks = getattr(scheduler_output, "num_scheduled_tokens", None)
                    if sched_toks:
                        best_cap: int | None = None
                        reqs = getattr(self_sched, "requests", None) or {}
                        for rid in sched_toks.keys():
                            req = reqs.get(rid)
                            sp = getattr(req, "sampling_params", None) if req is not None else None
                            xargs = getattr(sp, "extra_args", None) if sp is not None else None
                            raw_m = None
                            if isinstance(xargs, dict):
                                raw_m = xargs.get("lex4_mode")
                                if raw_m is None:
                                    raw_m = xargs.get("lexicon_mode")
                            if normalize_lexicon_mode(raw_m, default=pg.default_mode) == "exact":
                                raw_cap = None
                                if isinstance(xargs, dict):
                                    raw_cap = xargs.get("lex4_exact_spec_tokens")
                                    if raw_cap is None:
                                        raw_cap = xargs.get("lexicon_exact_spec_tokens")
                                if raw_cap is not None:
                                    try:
                                        cap = int(raw_cap)
                                    except (TypeError, ValueError):
                                        cap = exact_spec_default
                                else:
                                    cap = exact_spec_default
                                if cap >= 0 and (best_cap is None or cap < best_cap):
                                    best_cap = cap
                        if best_cap is not None:
                            cur = scheduler_output.resolve_num_spec_tokens_to_schedule(self_sched.num_spec_tokens)
                            if cur > best_cap:
                                scheduler_output.num_spec_tokens_to_schedule = best_cap
                return _orig_upd_after(self_sched, scheduler_output, *args, **kwargs)

            _sched_mod.Scheduler._update_after_schedule = _v4_update_after_schedule
            _sched_mod.Scheduler._lexicon_v4_exact_spec_hook = True
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: could not install exact spec cap hook: {exc}", flush=True)

    _STATE["mode_hooked"] = True
    print(
        f"[lexicon_v4] live mode dial armed (default={pager.default_mode}, exact_spec_cap={exact_spec_default}, "
        f"modes=fast|balanced|exact via vllm_xargs.lexicon_mode)",
        flush=True,
    )


def _install_opt_in_routing_logger(log_dir: str) -> None:
    """Opt-in zero-overhead (env-gated) pre-top-k router logit logger for calibration prefills.

    Only installed when `LEXICON_V4_LOG_ROUTING_DIR` is explicitly set. Only records eager
    (non-CUDA-graph) steps when `<log_dir>/ACTIVE` exists and holds a sample ID.
    """
    out_root = Path(log_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    active_file = out_root / "ACTIVE"
    first_l = _STATE["first_layer"]
    last_l = _STATE["last_layer"]
    log_state: dict[str, Any] = {"sid": None, "chunk": 0, "buf": {}}

    # Dump per-layer router biases & metadata once
    meta: dict[str, Any] = {"layers": {}}
    for rtl, rtr in _STATE["all_routers"]:
        if rtr is None:
            continue
        b = getattr(rtr, "e_score_correction_bias", None)
        meta["layers"][int(rtl.layer_index)] = {
            "scoring_func": str(getattr(rtr, "scoring_func", "sigmoid") or "sigmoid"),
            "top_k": int(getattr(rtr, "top_k", rtl.top_k)),
            "renormalize": bool(getattr(rtr, "renormalize", True)),
            "scale": float(getattr(rtr, "routed_scaling_factor", 1.0)),
            "bias": b.detach().float().cpu() if b is not None else None,
        }
    torch.save(meta, out_root / "router_meta.pt")

    for rtl, rtr in _STATE["all_routers"]:
        if rtr is None:
            continue
        orig_fn = rtr.select_experts
        l_idx = int(rtl.layer_index)

        def _make_logged(fn, li: int):
            def _logged_select(hidden_states, router_logits, *args, **kwargs):
                if not torch.cuda.is_current_stream_capturing():
                    if li == first_l:
                        if active_file.exists():
                            sid = active_file.read_text().strip()
                            if sid != log_state["sid"]:
                                log_state["sid"] = sid
                                log_state["chunk"] = 0
                            log_state["buf"] = {}
                        else:
                            log_state["sid"] = None
                    sid = log_state["sid"]
                    if sid:
                        log_state["buf"][li] = router_logits.detach().to(torch.float16).cpu()
                        if li == last_l and log_state["buf"]:
                            c_idx = log_state["chunk"]
                            tmp_p = out_root / f"{sid}.c{c_idx}.pt.tmp"
                            fin_p = out_root / f"{sid}.c{c_idx}.pt"
                            torch.save(log_state["buf"], tmp_p)
                            tmp_p.rename(fin_p)
                            log_state["chunk"] = c_idx + 1
                            log_state["buf"] = {}
                return fn(hidden_states, router_logits, *args, **kwargs)
            return _logged_select

        rtr.select_experts = _make_logged(orig_fn, l_idx)
    print(f"[lexicon_v4] opt-in routing logger armed on {len(meta['layers'])} MoE layers -> {out_root}", flush=True)


def _wrap_router_for_pager(router, rt_layer, global_pager) -> None:
    """Wrap any vLLM FusedMoERouter.select_experts with zero-sync, CUDA-graph-safe resident rerouting."""
    from .pager import fused_route_resident_cuda, reroute_to_resident

    orig_select = router.select_experts
    scoring_func = str(getattr(router, "scoring_func", "softmax") or "softmax")
    bias = getattr(router, "e_score_correction_bias", None)
    renormalize = bool(getattr(router, "renormalize", True))
    scale = float(getattr(router, "routed_scaling_factor", 1.0))
    n_group = int(getattr(router, "num_expert_group", 0) or 0)
    topk_group = int(getattr(router, "topk_group", 0) or 0)
    grouped = (n_group > 1 and 0 < topk_group < n_group)
    top_k = int(getattr(router, "top_k", rt_layer.top_k))
    lp = rt_layer.pager
    assert lp is not None
    miss_thr = float(os.environ.get("LEXICON_V4_DECODE_MISS_THR", "0.15"))
    dev = rt_layer.device
    c0 = torch.tensor(0, dtype=torch.int32, device=dev)
    c1 = torch.tensor(1, dtype=torch.int32, device=dev)
    c2 = torch.tensor(2, dtype=torch.int32, device=dev)
    layer_idx = rt_layer.layer_index

    def _v4_select_experts(hidden_states, router_logits, *args, **kwargs):
        capturing = torch.cuda.is_current_stream_capturing()
        T = int(router_logits.shape[0])
        if not capturing and layer_idx == _STATE.get("first_paged_layer"):
            global_pager.commit_ready_on_stream0()

        mode = "balanced" if capturing else global_pager.step_mode

        # Live `exact` mode: 0% routing approximation (un-rerouted top-K + exact sync miss-fetch!)
        if not capturing and mode == "exact":
            raw_w, raw_ids = orig_select(hidden_states, router_logits, *args, **kwargs)
            if T <= 16:
                lp.prepare_decode_exact(raw_ids, raw_w)
            return raw_w, raw_ids

        # Fast 1-launch incremental warp-shuffle CUDA decode router + resident reroute (~6 us total!):
        # Replaces BOTH vLLM single_group_topk AND Triton _v4_reroute_resident_kernel (69 us live!).
        if (T <= 16 or capturing) and not grouped:
            direct = fused_route_resident_cuda(
                router_logits, rt_layer.e_to_loc_fc1,
                scoring_func=scoring_func, bias=bias, renormalize=renormalize, scale=scale,
                top_k=top_k, flags_gpu=lp.flags_gpu, mass_gpu=lp.mass_gpu, miss_thr=miss_thr,
            )
            if direct is not None:
                return direct

        raw_w, raw_ids = orig_select(hidden_states, router_logits, *args, **kwargs)
        if T > 16 and not capturing:
            if lp.prefill_sync_max < 0:
                return raw_w, raw_ids
            if mode == "fast":
                lp.prepare_prefill_adaptive(raw_ids, raw_w, sync_cap_override=0, async_cap_override=0)
            else:
                lp.prepare_prefill_adaptive(raw_ids, raw_w)
            return reroute_to_resident(
                router_logits, raw_w, raw_ids, rt_layer.e_to_loc_fc1,
                scoring_func=scoring_func, bias=bias, renormalize=renormalize, scale=scale,
                n_group=n_group, topk_group=topk_group, top_k=top_k,
                flags_gpu=None, mass_gpu=None, miss_thr=miss_thr, c0=c0, c1=c1, c2=c2,
            )
        return reroute_to_resident(
            router_logits, raw_w, raw_ids, rt_layer.e_to_loc_fc1,
            scoring_func=scoring_func, bias=bias, renormalize=renormalize, scale=scale,
            n_group=n_group, topk_group=topk_group, top_k=top_k,
            flags_gpu=lp.flags_gpu, mass_gpu=lp.mass_gpu, miss_thr=miss_thr, c0=c0, c1=c1, c2=c2,
        )

    router.select_experts = _v4_select_experts
    rt_layer._router_rerouted = True


def _get_manifest_layers(model_path: str) -> set[int]:
    p = Path(model_path) / "lex4-manifest.json"
    if not p.exists():
        return set()
    from .runtime import load_lex4_manifest

    m = load_lex4_manifest(model_path)
    return {int(k) for k in m.get("layers", {}).keys()}


def _build_classes():
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.config import get_current_vllm_config
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.logger import init_logger
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
        FusedMoEQuantDesc,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
    from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
        MoEPrepareAndFinalizeNoDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
    from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey

    from .runtime import (
        LexiconV4MoELayer,
        LexiconV4Workspace,
        load_lex4_manifest,
        release_pinned_staging,
    )

    logger = init_logger(__name__)

    class LexiconV4Experts(mk.FusedMoEExpertsModular):
        """Universal zero-sync Blackwell PTX MMA + Unified Decode GEMV MoE backend for vLLM."""

        def __init__(
            self,
            moe_config: FusedMoEConfig,
            quant_config: FusedMoEQuantConfig,
            rt_layer: LexiconV4MoELayer,
            workspace: LexiconV4Workspace,
        ):
            super().__init__(moe_config, quant_config)
            self._rt_layer = rt_layer
            self._ws = workspace

        @staticmethod
        def _supports_activation(activation: MoEActivation) -> bool:
            return activation in (MoEActivation.SILU, MoEActivation.SWIGLUOAI_UNINTERLEAVE)

        @staticmethod
        def _supports_current_device() -> bool:
            return torch.cuda.is_available()

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            return False

        @staticmethod
        def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
            return (
                not moe_parallel_config.use_ep
                and moe_parallel_config.ep_size == 1
                and not moe_parallel_config.use_all2all_kernels
                and not moe_parallel_config.enable_eplb
            )

        @staticmethod
        def _supports_quant_scheme(
            weight_key: QuantKey | None,
            activation_key: QuantKey | None,
        ) -> bool:
            return True

        @staticmethod
        def activation_format() -> mk.FusedMoEActivationFormat:
            return mk.FusedMoEActivationFormat.Standard

        def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
            return TopKWeightAndReduceNoOP()

        def moe_problem_size(
            self,
            a1: torch.Tensor,
            w1: torch.Tensor,
            w2: torch.Tensor,
            topk_ids: torch.Tensor,
        ) -> tuple[int, int, int, int, int]:
            del w1, w2
            return (
                self._rt_layer.E,
                int(a1.size(0)),
                self._rt_layer.fc1_n,
                int(a1.size(-1)),
                int(topk_ids.size(1)),
            )

        def workspace_shapes(
            self,
            M: int,
            N: int,
            K: int,
            topk: int,
            global_num_experts: int,
            local_num_experts: int,
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            activation: MoEActivation,
        ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
            del N, topk, global_num_experts, local_num_experts, expert_tokens_meta, activation
            # Shared LexiconV4Workspace manages scratch across all layers -> minimal caller workspace!
            return (1,), (1,), (M, K)

        def apply(
            self,
            output: torch.Tensor,
            hidden_states: torch.Tensor,
            w1: torch.Tensor,
            w2: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            activation: MoEActivation,
            global_num_experts: int,
            expert_map: torch.Tensor | None,
            a1q_scale: torch.Tensor | None,
            a2_scale: torch.Tensor | None,
            workspace13: torch.Tensor | None,
            workspace2: torch.Tensor | None,
            expert_tokens_meta: mk.ExpertTokensMetadata | None,
            apply_router_weight_on_input: bool | None,
        ) -> None:
            del w1, w2, activation, global_num_experts, a1q_scale, a2_scale
            del workspace13, workspace2, expert_tokens_meta
            if expert_map is not None:
                raise ValueError("Lexicon v4 TP MoE does not take an external expert_map")
            if apply_router_weight_on_input:
                raise ValueError("Lexicon v4 applies router weights in FC2 epilogue")
            # Eager step boundary fallback when router wrapper is not attached
            pager = _STATE.get("pager")
            if (
                pager is not None
                and not self._rt_layer._router_rerouted
                and self._rt_layer.layer_index == _STATE.get("first_paged_layer")
                and not torch.cuda.is_current_stream_capturing()
            ):
                pager.commit_ready_on_stream0()
            self._rt_layer.forward(hidden_states, topk_ids, topk_weights, output, self._ws)

    class LexiconV4MoEMethod(FusedMoEMethodBase):
        """Universal vLLM FusedMoE quantization method backed by self-describing `.lex4` files."""

        def __init__(self, moe: FusedMoEConfig) -> None:
            super().__init__(moe)
            parallel = moe.moe_parallel_config
            if (
                parallel.use_ep
                or parallel.ep_size != 1
                or parallel.dp_size != 1
                or parallel.use_all2all_kernels
                or parallel.enable_eplb
            ):
                raise NotImplementedError("Lexicon v4 supports tensor parallelism without EP or DP")
            if moe.in_dtype != torch.bfloat16 or moe.has_bias:
                raise ValueError("Lexicon v4 requires bias-free BF16 MoE activations")
            self.layer_index: int = -1
            self.num_experts: int = 0
            self.hidden_size: int = 0
            self.local_intermediate_size: int = 0
            self.moe_kernel: mk.FusedMoEKernel | None = None

        def create_weights(
            self,
            layer: RoutedExperts,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ) -> None:
            del extra_weight_attrs
            if params_dtype != torch.bfloat16:
                raise ValueError(f"Lexicon v4 requires BF16 activations, got {params_dtype}")
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", layer.layer_name)
            if match is None:
                raise ValueError(f"Lexicon v4 requires numbered layer name, got {layer.layer_name!r}")
            self.layer_index = int(match.group(1))
            self.num_experts = int(num_experts)
            self.hidden_size = int(hidden_size)
            self.local_intermediate_size = int(intermediate_size_per_partition)
            # 0-byte 3D placeholders; real 5-tier GPU pools load in process_weights_after_loading
            for name in ("w13_weight", "w2_weight"):
                layer.register_parameter(
                    name,
                    torch.nn.Parameter(torch.empty((0, 0, 0), dtype=torch.uint8), requires_grad=False),
                )

        def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
            del layer
            return FusedMoEQuantConfig(
                _a1=FusedMoEQuantDesc(),
                _a2=FusedMoEQuantDesc(),
                _w1=FusedMoEQuantDesc(dtype="lexicon_v4"),
                _w2=FusedMoEQuantDesc(dtype="lexicon_v4"),
            )

        def process_weights_after_loading(self, layer: RoutedExperts) -> None:
            if _STATE["load_t0"] is None:
                _STATE["load_t0"] = time.monotonic()

            root = Path(get_current_vllm_config().model_config.model)
            manifest = load_lex4_manifest(root)
            l_entry = manifest["layers"][str(self.layer_index)]
            fpath = root / l_entry["file"]

            tp = get_tensor_model_parallel_world_size()
            rank = get_tensor_model_parallel_rank()
            device = layer.w13_weight.device
            if device.type != "cuda":
                device = torch.device("cuda", torch.cuda.current_device())

            budget_gb = float(env_get("LEX4_CACHE_BUDGET_GB", "LEXICON_V4_CACHE_BUDGET_GB", "0") or "0")
            if budget_gb > 0.0:
                if "layer_budgets" not in _STATE:
                    from .pager import compute_global_layer_budgets

                    _STATE["layer_budgets"] = compute_global_layer_budgets(
                        root, manifest, budget_gb, tp_size=tp
                    )
                keep_fraction = float(_STATE["layer_budgets"].get(self.layer_index, 1.0))
            else:
                keep_fraction = 1.0

            rt_layer = LexiconV4MoELayer.from_file(
                fpath, device, tp_size=tp, tp_rank=rank, keep_fraction=keep_fraction, model_dir=root
            )
            if _STATE["first_layer"] is None or self.layer_index < _STATE["first_layer"]:
                _STATE["first_layer"] = self.layer_index
            if _STATE["last_layer"] is None or self.layer_index > _STATE["last_layer"]:
                _STATE["last_layer"] = self.layer_index
            _STATE["all_routers"].append((rt_layer, getattr(layer, "_lexicon_v4_router", None)))

            if rt_layer.pager is not None:
                from .pager import V4GlobalPager

                if _STATE.get("first_paged_layer") is None or self.layer_index < _STATE["first_paged_layer"]:
                    _STATE["first_paged_layer"] = self.layer_index
                if _STATE["pager"] is None:
                    _STATE["pager"] = V4GlobalPager(device)
                _STATE["pager"].register_layer(rt_layer.pager)
                _STATE["paged_routers"].append((rt_layer, getattr(layer, "_lexicon_v4_router", None)))
                res_b = sum(
                    rt_layer.pager.lengths[e]
                    for e in range(rt_layer.E)
                    if rt_layer.pager.alloc.is_resident(e)
                ) // tp
                _STATE["resident_bytes"] += res_b
            else:
                _STATE["resident_bytes"] += int(l_entry.get("total_bytes", 0)) // tp
            assert (rt_layer.E, rt_layer.H, rt_layer.I) == (
                self.num_experts,
                self.hidden_size,
                self.local_intermediate_size,
            ), (
                f"Lexicon v4 layer {self.layer_index} geometry mismatch: "
                f"file={(rt_layer.E, rt_layer.H, rt_layer.I)} vs vllm={(self.num_experts, self.hidden_size, self.local_intermediate_size)}"
            )

            ws_key = (str(device), rt_layer.H, rt_layer.I, rt_layer.E, rt_layer.top_k, rt_layer.gated)
            ws = _STATE["workspaces"].get(ws_key)
            if ws is None:
                init_toks = int(os.environ.get("LEXICON_V4_INIT_TOKENS", "512"))
                ws = LexiconV4Workspace(
                    rt_layer.H, rt_layer.I, rt_layer.E, rt_layer.top_k, device,
                    gated=rt_layer.gated, init_max_tokens=init_toks,
                )
                _STATE["workspaces"][ws_key] = ws

            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            backend = LexiconV4Experts(self.moe, self.moe_quant_config, rt_layer, ws)
            self.moe_kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), backend)

            _STATE["loaded_layers"] += 1
            _STATE["total_bytes"] += int(l_entry.get("total_bytes", 0)) // tp
            total_l = len(manifest["layers"])
            if _STATE["loaded_layers"] == total_l:
                release_pinned_staging()
            _trim_host_memory(empty_cuda=(_STATE["loaded_layers"] == total_l))
            if _STATE["loaded_layers"] == total_l:
                dt = max(time.monotonic() - _STATE["load_t0"], 1e-6)
                gb = _STATE["total_bytes"] / 1e9
                res_gb = _STATE["resident_bytes"] / 1e9
                pager = _STATE.get("pager")
                if pager is not None:
                    pager.finalize_flag_buffers()
                    wrapped_n = 0
                    for rtl, rtr in _STATE["paged_routers"]:
                        if rtr is not None:
                            _wrap_router_for_pager(rtr, rtl, pager)
                            wrapped_n += 1
                    pager.start()
                    if os.environ.get("LEXICON_V4_LOG_ROUTING_DIR"):
                        _install_opt_in_routing_logger(os.environ["LEXICON_V4_LOG_ROUTING_DIR"])
                    if os.environ.get("LEXICON_V4_THINK_CTRL") == "1":
                        from . import think_ctrl

                        think_ctrl.get_controller().register_routers(_STATE["all_routers"])
                    if not _STATE["pager_hooked"]:
                        from vllm.v1.worker.gpu import cudagraph_utils as _cgu

                        _mgr_model = _cgu.ModelCudaGraphManager
                        _orig_run_fg = _mgr_model.run_fullgraph

                        def _v4_pager_run_fullgraph(self_mgr, desc):
                            pg = _STATE.get("pager")
                            if pg is not None:
                                pg.commit_ready_before_graph()
                            res = _orig_run_fg(self_mgr, desc)
                            if pg is not None:
                                pg.post_step_harvest()
                            return res

                        _mgr_model.run_fullgraph = _v4_pager_run_fullgraph
                        _STATE["pager_hooked"] = True
                    _install_live_mode_hooks(pager)
                    pager.maybe_write_stats_file(force=True)
                    res_pct = 100.0 * res_gb / max(gb, 1e-6)
                    rtaq_total = sum(int(getattr(lp.alloc, "n_rtaq_forced", 0)) for lp in pager._layer_list)
                    odir_n = sum(1 for lp in pager._layer_list if getattr(lp, "fd_direct", -1) >= 0)
                    rtaq_msg = f", rtaq_pins={rtaq_total}" if rtaq_total > 0 else ""
                    print(
                        f"[lexicon_v4] loaded {total_l} MoE layers (TP={tp} rank={rank}, "
                        f"paged={len(pager._layer_list)}/{total_l}, unpaged={total_l - len(pager._layer_list)}): "
                        f"{res_gb:.2f} / {gb:.2f} GB resident ({res_pct:.1f}%) "
                        f"in {dt:.2f}s ({res_gb/dt:.2f} GB/s), resident-reroute={wrapped_n}/{len(pager._layer_list)}"
                        f"{rtaq_msg}, o_direct={odir_n}/{len(pager._layer_list)}, zero-doorbell async IO started!",
                        flush=True,
                    )
                else:
                    print(
                        f"[lexicon_v4] loaded {total_l} MoE layers (TP={tp} rank={rank}): "
                        f"{gb:.2f} GB in {dt:.2f}s ({gb/dt:.2f} GB/s), zero b12x autotune!",
                        flush=True,
                    )
            logger.info(
                "Lexicon v4 layer %d (rank %d/%d): fc1=%s fc2=%s",
                self.layer_index, rank, tp, rt_layer.counts_fc1, rt_layer.counts_fc2,
            )

        def apply(
            self,
            layer: RoutedExperts,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts=None,
            shared_experts_input: torch.Tensor | None = None,
            workspace=None,
        ) -> torch.Tensor:
            assert self.moe_kernel is not None
            return self.moe_kernel.apply(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
                workspace=workspace,
            )

    return LexiconV4Experts, LexiconV4MoEMethod


def register():
    """vLLM general plugin entry point: transparently route `.lex4` MoE layers to LexiconV4MoEMethod."""
    flag = env_opt("LEX4_ENABLED", "LEXICON_V4")
    if flag == "0":
        return None
    if flag is not None and flag != "1":
        raise ValueError(f"LEX4_ENABLED / LEXICON_V4 must be '1' or '0', got {flag!r}")

    if env_get("LEX4_THINK_CTRL", "LEXICON_V4_THINK_CTRL", "") == "1":
        from . import think_ctrl

        think_ctrl.install_hooks()

    if env_get("LEX4_ADAPT_GEAR", "LEXICON_ADAPT_GEAR", "") == "1":
        from .. import adapt_gear

        adapt_gear.patch()
        # Filter CUDA graph capture descriptors to the 2 active gears (e.g. d=2 -> q=3, d=7 -> q=8)
        # and keep DFlash2 draft model capture strictly at its native uniform query width!
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu import cudagraph_utils as _cgu

        _mgr_base = _cgu.CudaGraphManager
        _mgr_model = _cgu.ModelCudaGraphManager
        if not getattr(_mgr_base, "_lexicon_v4_ag_capture", False):
            _orig_cap = _mgr_base.capture

            def _v4_ag_capture(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs"):
                if isinstance(self, _mgr_model) and getattr(self, "_capture_descs", None):
                    keep_q = adapt_gear.active_query_lens()
                    for mode, descs in list(self._capture_descs.items()):
                        if mode == CUDAGraphMode.FULL:
                            filtered = [
                                d for d in descs
                                if getattr(d, "uniform_token_count", None) in keep_q
                            ]
                            if filtered:
                                self._capture_descs[mode] = filtered
                elif (
                    "dflash" in type(self).__name__.lower()
                    and getattr(self, "decode_query_len", 0) > 1
                    and getattr(self, "_capture_descs", None)
                ):
                    qlen = int(self.decode_query_len)
                    for mode, descs in list(self._capture_descs.items()):
                        filtered = [
                            d for d in descs
                            if getattr(d, "uniform_token_count", None) in (None, qlen)
                            and (d.num_tokens % qlen == 0)
                        ]
                        if filtered:
                            self._capture_descs[mode] = filtered
                return _orig_cap(self, create_forward_fn, progress_bar_desc)

            _mgr_base.capture = _v4_ag_capture
            _mgr_base._lexicon_v4_ag_capture = True

    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.quantization import fp8, modelopt

    if not getattr(MoERunner, "_lexicon_v4_router_link", False):
        _orig_runner_init = MoERunner.__init__

        def _v4_runner_init(self, *args, **kwargs):
            _orig_runner_init(self, *args, **kwargs)
            if getattr(self, "routed_experts", None) is not None and getattr(self, "router", None) is not None:
                self.routed_experts._lexicon_v4_router = self.router

        MoERunner.__init__ = _v4_runner_init
        MoERunner._lexicon_v4_router_link = True

    made: dict[str, Any] = {}

    def _get_method(layer):
        if "method" not in made:
            made["method"] = _build_classes()[1]
        return made["method"](layer.moe_config)

    def _should_claim(layer, prefix: str) -> bool:
        if not isinstance(layer, RoutedExperts):
            return False
        cfg = get_current_vllm_config()
        model_path = str(cfg.model_config.model)
        layers = _get_manifest_layers(model_path)
        if not layers:
            return False
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
        return bool(m and int(m.group(1)) in layers)

    patched = []
    for cfg_cls in (modelopt.ModelOptMixedPrecisionConfig, fp8.Fp8Config):
        if getattr(cfg_cls, "_lexicon_v4", False):
            continue
        orig = cfg_cls.get_quant_method

        def _make_wrapper(orig_fn):
            def _wrapped(self, layer, prefix):
                if _should_claim(layer, prefix):
                    return _get_method(layer)
                return orig_fn(self, layer, prefix)
            return _wrapped

        cfg_cls.get_quant_method = _make_wrapper(orig)
        cfg_cls._lexicon_v4 = True
        patched.append(cfg_cls.__name__)

    if patched:
        print(f"[lexicon_v4] universal plugin registered on {patched} (auto-detects lex4-manifest.json)", flush=True)

    # Universal zero-spill cooperative SM121a BF16 decode GEMV for unquantized BF16 layers (1<=M<=8).
    # Replaces slow cuBLASLt Ampere cutlass_80_wmma + splitKreduce on small-N/large-K & large-N cold-DRAM shapes
    # (up to 4.4-5.0x faster at T=3, +2.6 ms/step on chat, +0.8 ms/step on code; 100% CUDA-graph-safe!).
    if os.environ.get("LEXICON_V4_BF16_GEMV", "1") != "0":
        try:
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            if not getattr(UnquantizedLinearMethod, "_lexicon_v4_bf16_gemv", False):
                _orig_unq_apply = UnquantizedLinearMethod.apply
                _bf16_ext_box: list[Any] = [None]

                def _v4_unq_bf16_apply(self, layer, x, bias=None):
                    if bias is None and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
                        w = getattr(layer, "weight", None)
                        if w is not None and w.is_cuda and w.dtype == torch.bfloat16 and w.ndim == 2 and w.is_contiguous():
                            K = int(x.shape[-1])
                            M = int(x.numel() // K) if K > 0 else 0
                            N = int(w.shape[0])
                            if (
                                1 <= M <= 8
                                and int(w.shape[1]) == K
                                and (K & 7) == 0
                                and ((N <= 512 and K >= 1024) or (N >= 4096 and K >= 512))
                            ):
                                ext = _bf16_ext_box[0]
                                if ext is None:
                                    try:
                                        from .blackwell_mma import get_blackwell_mma_ext

                                        ext = get_blackwell_mma_ext()
                                    except Exception:
                                        ext = False
                                    _bf16_ext_box[0] = ext
                                if ext and hasattr(ext, "v43_bf16_gemv_coop"):
                                    x2 = x if x.ndim == 2 else x.view(M, K)
                                    out2 = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
                                    ext.v43_bf16_gemv_coop(x2, w, out2)
                                    return out2 if x.ndim == 2 else out2.view(*x.shape[:-1], N)
                    return _orig_unq_apply(self, layer, x, bias)

                UnquantizedLinearMethod.apply = _v4_unq_bf16_apply
                UnquantizedLinearMethod._lexicon_v4_bf16_gemv = True
        except Exception:
            pass
    return patched
