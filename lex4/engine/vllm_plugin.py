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
import inspect
import os
import re
import time
from pathlib import Path
from typing import Any

import torch

from ._env import env_get, env_opt


def _extract_trunk_layer_index(prefix: str) -> int | None:
    """Extract trunk decoder layer index from a vLLM module prefix, excluding MTP/DSpark draft layers."""
    if not prefix:
        return None
    for tag in ("mtp.", ".mtp.", "dspark.", ".dspark.", "draft.", ".draft."):
        if prefix.startswith(tag) or tag in prefix:
            return None
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    return int(m.group(1)) if m else None


def _lex4_noop_weight_loader(*args, **kwargs):
    """No-op weight loader for `.lex4` 0-byte placeholders (lets overlay BF16 dirs skip expert shards)."""
    del args
    if kwargs.get("return_success", False):
        return True
    return None


_lex4_noop_weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]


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

    _prof_steps = int(env_get("LEX4_CUDA_PROF_STEPS", "LEXICON_CUDA_PROF_STEPS", "0") or "0")
    _prof_st: dict[str, Any] = {"seen": 0, "prof": None, "t0": 0.0, "done": False}

    def _v4_execute_model(self_mr, scheduler_output, *args, **kwargs):
        pg = _STATE.get("pager")
        if pg is None:
            return _orig_exec(self_mr, scheduler_output, *args, **kwargs)
        dummy_run = bool(kwargs.get("dummy_run", args[1] if len(args) >= 2 else False))
        tot_tok = getattr(scheduler_output, "total_num_scheduled_tokens", 0)
        if dummy_run or tot_tok == 0:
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
        if _prof_steps > 0 and not _prof_st["done"] and tot_tok <= 8:
            _prof_st["seen"] += 1
            if _prof_st["seen"] == 15:
                torch.cuda.synchronize()
                _prof_st["t0"] = time.perf_counter()
                p = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                )
                p.__enter__()
                _prof_st["prof"] = p
        try:
            return _orig_exec(self_mr, scheduler_output, *args, **kwargs)
        finally:
            if _prof_st["prof"] is not None and _prof_st["seen"] >= 15 + _prof_steps - 1:
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - _prof_st["t0"]) * 1000.0
                p = _prof_st["prof"]
                _prof_st["prof"] = None
                _prof_st["done"] = True
                p.__exit__(None, None, None)
                print(
                    f"\n=== [lex4_cuda_prof] {_prof_steps} decode steps: wall={dt_ms:.2f} ms ({dt_ms/_prof_steps:.2f} ms/step) ===",
                    flush=True,
                )
                print(
                    p.key_averages().table(sort_by="self_cuda_time_total", row_limit=45),
                    flush=True,
                )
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
    save_acts = (env_get("LEX4_LOG_ACTIVATIONS", "LEXICON_V4_LOG_ACTIVATIONS", "0") or "0") == "1"
    first_l = _STATE["first_layer"]
    last_l = _STATE["last_layer"]
    log_state: dict[str, Any] = {"sid": None, "chunk": 0, "buf": {}, "split": "calib"}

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
                            raw_s = active_file.read_text().strip()
                            if "/" in raw_s:
                                sp, sid = raw_s.rsplit("/", 1)
                            else:
                                sp, sid = "calib", raw_s
                            if sid != log_state["sid"] or sp != log_state["split"]:
                                log_state["sid"] = sid
                                log_state["split"] = sp
                                log_state["chunk"] = 0
                            log_state["buf"] = {}
                        else:
                            log_state["sid"] = None
                    sid = log_state["sid"]
                    if sid:
                        if save_acts:
                            sp_dir = out_root / log_state["split"]
                            sp_dir.mkdir(parents=True, exist_ok=True)
                            c_idx = log_state["chunk"]
                            p_tmp = sp_dir / f"L{li:02d}_{sid}_c{c_idx}.pt.tmp"
                            p_fin = sp_dir / f"L{li:02d}_{sid}_c{c_idx}.pt"
                            torch.save(
                                {
                                    "x": hidden_states.detach().to(torch.bfloat16).cpu(),
                                    "logits": router_logits.detach().to(torch.float16).cpu(),
                                },
                                p_tmp,
                            )
                            p_tmp.rename(p_fin)
                            if li == last_l:
                                log_state["chunk"] = c_idx + 1
                        else:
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
    print(
        f"[lexicon_v4] opt-in routing logger armed on {len(meta['layers'])} MoE layers "
        f"(save_acts={int(save_acts)}) -> {out_root}",
        flush=True,
    )


def _wrap_router_for_pager(router, rt_layer, global_pager) -> None:
    """Wrap any vLLM FusedMoERouter.select_experts with zero-sync, CUDA-graph-safe resident rerouting."""
    from .pager import fused_route_resident_cuda, reroute_to_resident

    orig_select = router.select_experts
    scoring_func = str(getattr(router, "scoring_func", "softmax") or "softmax")
    _raw_bias = getattr(router, "e_score_correction_bias", None)
    bias = _raw_bias.detach() if isinstance(_raw_bias, torch.Tensor) else None
    _raw_bvl = getattr(router, "bias_vl", None)
    bias_vl = _raw_bvl.detach() if isinstance(_raw_bvl, torch.Tensor) else None
    img_lo = int(getattr(router, "image_sentinel_lo", 0) or 0)
    renormalize = bool(getattr(router, "renormalize", True))
    scale = float(getattr(router, "routed_scaling_factor", 1.0))
    n_group = int(getattr(router, "num_expert_group", 0) or 0)
    topk_group = int(getattr(router, "topk_group", 0) or 0)
    grouped = (n_group > 1 and 0 < topk_group < n_group)
    top_k = int(getattr(router, "top_k", rt_layer.top_k))
    lp = rt_layer.pager
    assert lp is not None
    miss_thr = float(env_get("LEX4_DECODE_MISS_THR", "LEXICON_V4_DECODE_MISS_THR", "0.15"))
    rank1_thr = float(env_get("LEX4_DECODE_RANK1_MISS_THR", "LEXICON_V4_DECODE_RANK1_MISS_THR", "0.0"))
    zd_global = env_get("LEX4_MISS_ZERO_DROP", "LEXICON_V4_MISS_ZERO_DROP", "0") != "0"
    zd_exempt_raw = (env_get("LEX4_ZERO_DROP_EXEMPT_LAYERS", "LEXICON_V4_ZERO_DROP_EXEMPT_LAYERS", "") or "").strip()
    zd_exempt = {int(x) for x in zd_exempt_raw.split(",") if x.strip().isdigit()} if zd_exempt_raw else set()
    dev = rt_layer.device
    c0 = torch.tensor(0, dtype=torch.int32, device=dev)
    c1 = torch.tensor(1, dtype=torch.int32, device=dev)
    c2 = torch.tensor(2, dtype=torch.int32, device=dev)
    layer_idx = rt_layer.layer_index
    layer_zero_drop = zd_global and (layer_idx not in zd_exempt)
    wss = _STATE.get("workspaces") or {}
    ws_alive = next(iter(wss.values())).alive_mask if wss else None

    def _v4_select_experts(hidden_states, router_logits, *args, **kwargs):
        capturing = torch.cuda.is_current_stream_capturing()
        T = int(router_logits.shape[0])
        if not capturing and layer_idx == _STATE.get("first_paged_layer"):
            global_pager.commit_ready_on_stream0()

        mode = "balanced" if capturing else global_pager.step_mode
        input_ids = kwargs.get("input_ids")

        # Live `exact` mode: 0% routing approximation (un-rerouted top-K + exact sync miss-fetch!)
        if not capturing and mode == "exact":
            raw_w, raw_ids = orig_select(hidden_states, router_logits, *args, **kwargs)
            if T <= 16:
                lp.prepare_decode_exact(raw_ids, raw_w)
            return raw_w, raw_ids

        # Fast 1-launch incremental warp-shuffle CUDA decode router + C2 zero-drop / bias_vl (~6 us total!):
        if (T <= 16 or capturing) and not grouped:
            direct = fused_route_resident_cuda(
                router_logits, rt_layer.e_to_loc_fc1,
                scoring_func=scoring_func, bias=bias,
                bias_vl=bias_vl, input_ids=input_ids, image_sentinel_lo=img_lo,
                renormalize=renormalize, scale=scale,
                top_k=top_k, flags_gpu=lp.flags_gpu, mass_gpu=lp.mass_gpu, miss_thr=miss_thr,
                alive_mask=ws_alive if T <= 64 else None,
                zero_drop=layer_zero_drop, rank1_miss_thr=rank1_thr,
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
                scoring_func=scoring_func, bias=bias,
                bias_vl=bias_vl, input_ids=input_ids, image_sentinel_lo=img_lo,
                renormalize=renormalize, scale=scale,
                n_group=n_group, topk_group=topk_group, top_k=top_k,
                flags_gpu=None, mass_gpu=None, miss_thr=miss_thr,
                zero_drop=layer_zero_drop, rank1_miss_thr=0.0,
                c0=c0, c1=c1, c2=c2,
            )
        return reroute_to_resident(
            router_logits, raw_w, raw_ids, rt_layer.e_to_loc_fc1,
            scoring_func=scoring_func, bias=bias,
            bias_vl=bias_vl, input_ids=input_ids, image_sentinel_lo=img_lo,
            renormalize=renormalize, scale=scale,
            n_group=n_group, topk_group=topk_group, top_k=top_k,
            flags_gpu=lp.flags_gpu, mass_gpu=lp.mass_gpu, miss_thr=miss_thr,
            zero_drop=layer_zero_drop, rank1_miss_thr=rank1_thr,
            c0=c0, c1=c1, c2=c2,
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
        set_model_layer_topology,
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
            if getattr(moe, "num_fused_shared_experts", 0):
                raise NotImplementedError(
                    "Lexicon v4 keeps shared experts separate in native BF16; disable fuse_shared_experts"
                )
            self.layer_index: int = -1
            self.num_experts: int = 0
            self.hidden_size: int = 0
            self.local_intermediate_size: int = 0
            self.moe_kernel: mk.FusedMoEKernel | None = None
            self._mk_accepts_workspace: bool = False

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
            idx = _extract_trunk_layer_index(layer.layer_name)
            if idx is None:
                raise ValueError(f"Lexicon v4 requires numbered trunk layer name, got {layer.layer_name!r}")
            self.layer_index = idx
            self.num_experts = int(num_experts)
            self.hidden_size = int(hidden_size)
            self.local_intermediate_size = int(intermediate_size_per_partition)
            # 0-byte 3D placeholders with no-op weight_loader; real 5-tier GPU pools load in process_weights_after_loading
            try:
                from vllm.model_executor.utils import set_weight_attrs
            except Exception:
                set_weight_attrs = None
            for name in ("w13_weight", "w2_weight"):
                p = torch.nn.Parameter(torch.empty((0, 0, 0), dtype=torch.uint8), requires_grad=False)
                if set_weight_attrs is not None:
                    set_weight_attrs(p, {"weight_loader": _lex4_noop_weight_loader})
                else:
                    p.weight_loader = _lex4_noop_weight_loader  # type: ignore[attr-defined]
                layer.register_parameter(name, p)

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
                default_init = max(512, int(rt_layer.max_prefill_chunk or 512))
                init_toks = int(os.environ.get("LEXICON_V4_INIT_TOKENS", str(default_init)))
                ws = LexiconV4Workspace(
                    rt_layer.H, rt_layer.I, rt_layer.E, rt_layer.top_k, device,
                    gated=rt_layer.gated, init_max_tokens=init_toks,
                )
                _STATE["workspaces"][ws_key] = ws

            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            backend = LexiconV4Experts(self.moe, self.moe_quant_config, rt_layer, ws)
            self.moe_kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), backend)
            self._mk_accepts_workspace = "workspace" in inspect.signature(self.moe_kernel.apply).parameters

            _STATE["loaded_layers"] += 1
            _STATE["total_bytes"] += int(l_entry.get("total_bytes", 0)) // tp
            total_l = len(manifest["layers"])
            if _STATE["loaded_layers"] == total_l:
                _tcfg = getattr(get_current_vllm_config().model_config, "hf_text_config", None)
                _dspark_taps = getattr(_tcfg, "dspark_target_layer_ids", None)
                _aux_taps = tuple(int(x) for x in _dspark_taps) if _dspark_taps else None
                set_model_layer_topology(last_moe_layer=_STATE["last_layer"], aux_tap_layers=_aux_taps)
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
                        if hasattr(_mgr_model, "run_pw_graph"):
                            _orig_run_pw = _mgr_model.run_pw_graph

                            def _v4_pager_run_pw_graph(self_mgr, *a, **kw):
                                pg = _STATE.get("pager")
                                active = (
                                    pg is not None
                                    and getattr(self_mgr, "_graphs_captured", False)
                                    and not torch.cuda.is_current_stream_capturing()
                                )
                                if active:
                                    pg.commit_ready_before_graph()
                                res = _orig_run_pw(self_mgr, *a, **kw)
                                if active:
                                    pg.post_step_harvest()
                                return res

                            _mgr_model.run_pw_graph = _v4_pager_run_pw_graph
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
            **kwargs,
        ) -> torch.Tensor:
            del kwargs
            assert self.moe_kernel is not None
            call_kwargs: dict[str, Any] = {
                "hidden_states": x,
                "w1": layer.w13_weight,
                "w2": layer.w2_weight,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids,
                "activation": layer.activation,
                "global_num_experts": layer.global_num_experts,
                "expert_map": layer.expert_map,
                "apply_router_weight_on_input": layer.apply_router_weight_on_input,
                "shared_experts": shared_experts,
                "shared_experts_input": shared_experts_input,
            }
            if self._mk_accepts_workspace:
                call_kwargs["workspace"] = workspace
            return self.moe_kernel.apply(**call_kwargs)

    return LexiconV4Experts, LexiconV4MoEMethod


def _install_qwen4_dflash_hooks() -> None:
    """Enable DFlash / DFlash2 speculative decoding on Qwen4Exp models (zero overhead when inactive).

    1. Allows `method in {"dflash", "dflash2"}` in `Qwen4ExpForConditionalGenerationConfig`.
    2. Implements the `SupportsEagle3` auxiliary hidden-state tap contract on
       `Qwen4ExpForConditionalGeneration` / `Qwen4ExpForCausalLM` / `Qwen4ExpModel` by
       capturing the already-computed next-layer `attn_hyper_connection` mixed single-stream
       `block_input` at the requested `aux_hidden_state_layers` (zero extra FLOPs or copies).
    """
    try:
        from vllm.model_executor.models import config as _vllm_model_cfg
        from vllm.models.qwen4_exp.nvidia import model as _q4_mod
    except Exception:
        return

    # 1) Allow dflash / dflash2 in Qwen4ExpForConditionalGenerationConfig.verify_and_update_config
    q4_cfg_cls = getattr(_vllm_model_cfg, "Qwen4ExpForConditionalGenerationConfig", None)
    if q4_cfg_cls is not None and not getattr(q4_cfg_cls, "_lex4_dflash_cfg", False):
        _orig_verify = q4_cfg_cls.verify_and_update_config

        @staticmethod
        def _v4_qwen4_verify_and_update_config(vllm_config):
            spec_cfg = getattr(vllm_config, "speculative_config", None)
            method = getattr(spec_cfg, "method", None) if spec_cfg is not None else None
            if method in ("dflash", "dflash2"):
                # Temporarily satisfy the stock allowlist without altering any other config fields.
                orig_method = spec_cfg.method
                spec_cfg.method = "mtp"
                try:
                    return _orig_verify(vllm_config)
                finally:
                    spec_cfg.method = orig_method
            return _orig_verify(vllm_config)

        q4_cfg_cls.verify_and_update_config = _v4_qwen4_verify_and_update_config
        q4_cfg_cls._lex4_dflash_cfg = True

    # 2) Wire SupportsEagle3 aux hidden-state capture on Qwen4ExpModel / CausalLM / VL
    q4_model_cls = getattr(_q4_mod, "Qwen4ExpModel", None)
    q4_lm_cls = getattr(_q4_mod, "Qwen4ExpForCausalLM", None)
    q4_vl_cls = getattr(_q4_mod, "Qwen4ExpForConditionalGeneration", None)
    if q4_model_cls is None or getattr(q4_model_cls, "_lex4_dflash_aux", False):
        return

    _orig_q4_model_forward = q4_model_cls.forward

    def _v4_qwen4_model_forward(self, *args, **kwargs):
        aux_layers = getattr(self, "aux_hidden_state_layers", ())
        if not aux_layers:
            return _orig_q4_model_forward(self, *args, **kwargs)
        buf: list[torch.Tensor] = []
        self._lex4_aux_buf = buf
        try:
            out = _orig_q4_model_forward(self, *args, **kwargs)
        finally:
            self._lex4_aux_buf = None
        if isinstance(out, torch.Tensor):
            return out, buf
        return out

    def _v4_set_model_aux_layers(self, layers: tuple[int, ...]) -> None:
        from .runtime import set_model_layer_topology

        layer_tuple = tuple(sorted(set(int(i) for i in layers)))
        self.aux_hidden_state_layers = layer_tuple
        set_model_layer_topology(aux_tap_layers=layer_tuple)
        self._lex4_aux_buf = None
        for idx in layer_tuple:
            if not (self.start_layer <= idx < self.end_layer):
                continue
            dec_layer = self.layers[idx]
            hc = getattr(dec_layer, "attn_hyper_connection", None)
            if hc is None or getattr(hc, "_lex4_aux_hooked", False):
                continue
            orig_cam = hc.combine_and_mix
            orig_mix = hc.mix
            model_ref = self

            def _make_cam(fn, mref):
                def _wrapped_cam(*a, **kw):
                    hs, block_in, inj = fn(*a, **kw)
                    buf = getattr(mref, "_lex4_aux_buf", None)
                    if buf is not None:
                        buf.append(block_in)
                    return hs, block_in, inj
                return _wrapped_cam

            def _make_mix(fn, mref):
                def _wrapped_mix(*a, **kw):
                    hs, block_in, inj = fn(*a, **kw)
                    buf = getattr(mref, "_lex4_aux_buf", None)
                    if buf is not None:
                        buf.append(block_in)
                    return hs, block_in, inj
                return _wrapped_mix

            hc.combine_and_mix = _make_cam(orig_cam, model_ref)
            hc.mix = _make_mix(orig_mix, model_ref)
            hc._lex4_aux_hooked = True

    q4_model_cls.aux_hidden_state_layers = ()
    q4_model_cls.forward = _v4_qwen4_model_forward
    q4_model_cls._set_aux_hidden_state_layers = _v4_set_model_aux_layers
    q4_model_cls._lex4_dflash_aux = True

    def _default_aux_layers(num_layers: int) -> tuple[int, ...]:
        return (2, num_layers // 2, num_layers - 3)

    if q4_lm_cls is not None and not getattr(q4_lm_cls, "_lex4_dflash_aux", False):
        q4_lm_cls.supports_eagle3 = True
        q4_lm_cls.has_own_lm_head = False
        q4_lm_cls.has_own_embed_tokens = False
        q4_lm_cls.set_aux_hidden_state_layers = lambda self, layers: self.model._set_aux_hidden_state_layers(layers)
        q4_lm_cls.get_eagle3_default_aux_hidden_state_layers = lambda self: _default_aux_layers(len(self.model.layers))
        q4_lm_cls._lex4_dflash_aux = True

    if q4_vl_cls is not None and not getattr(q4_vl_cls, "_lex4_dflash_aux", False):
        q4_vl_cls.supports_eagle3 = True
        q4_vl_cls.has_own_lm_head = False
        q4_vl_cls.has_own_embed_tokens = False
        q4_vl_cls.set_aux_hidden_state_layers = lambda self, layers: self.language_model.set_aux_hidden_state_layers(layers)
        q4_vl_cls.get_eagle3_default_aux_hidden_state_layers = lambda self: self.language_model.get_eagle3_default_aux_hidden_state_layers()
        q4_vl_cls._lex4_dflash_aux = True


def _install_sm121_cake_qsa_nvfp4_hook() -> None:
    """Enable FlashInfer Cake QSA NVFP4 KV-cache kernels natively on SM121 (DGX Spark GB10)."""
    if env_get("LEX4_SM121_CAKE_NVFP4", "LEXICON_SM121_CAKE_NVFP4", "1") == "0":
        return
    try:
        if not torch.cuda.is_available():
            return
        if torch.cuda.get_device_capability(0) != (12, 1):
            return
        from flashinfer.experimental.cake_qsa_nvfp4 import cake_build, cake_jit

        if getattr(cake_build, "_lex4_sm121_patched", False):
            return

        cake_jit.ARCH_BY_CAPABILITY[(12, 1)] = "sm_120a"
        cake_jit.device_arch.cache_clear()

        _orig_prebuilt = cake_build.prebuilt_path
        _orig_load = cake_build.load_library

        def _sm121_prebuilt(name: str) -> Path:
            if name.endswith("_sm_120a"):
                return cake_build._PACKAGE / "aot" / f"__lex4_force_jit_{name}.so"
            return _orig_prebuilt(name)

        def _sm121_jit_spec(name: str):
            entry = cake_build._entry(name)
            gen_jit_spec, get_cuda_version = cake_build._jit_toolchain(name)
            document = cake_build.manifest()
            cuda = cake_build._local_cuda_version(get_cuda_version)
            raw_flags = [
                *document["arch_flags"][entry["arch"]],
                *entry["nvcc_flags"],
                *cake_build._conditional_flags(entry["nvcc_flags_if"], cuda),
            ]
            flags = [f.replace("120a", "121a").replace("120", "121") for f in raw_flags]
            include_dirs = [cake_build._PACKAGE / d for d in document["common"]["include_dirs"]]
            return gen_jit_spec(
                f"{name}_sm121a_{entry['closure_sha256'][:20]}",
                cake_build._verified_sources(entry),
                extra_cuda_cflags=flags,
                extra_ldflags=list(document["common"]["link_flags"]),
                extra_include_paths=include_dirs,
                use_fast_math=False,
            )

        def _sm121_load(name: str):
            if name.endswith("_sm_120a"):
                return _sm121_jit_spec(name).build_and_load()
            return _orig_load(name)

        cake_build.prebuilt_path = _sm121_prebuilt
        cake_build.jit_spec = _sm121_jit_spec
        cake_build.load_library = _sm121_load
        cake_jit.load.cache_clear()
        cake_build._lex4_sm121_patched = True
        print("[lexicon_v4] Cake QSA NVFP4 KV-cache native sm_121a JIT hook armed", flush=True)
    except Exception:
        pass


def _install_sm121_qwen4_fast_hooks() -> None:
    """Enable Blackwell SM121a Qwen4Exp fused HC + QSA kernels gated on sm_90/sm_100/sm_120."""
    enable_hc = env_get("LEX4_SM121_HC_FUSED", "LEXICON_SM121_HC_FUSED", "0") == "1"
    enable_hc_cutedsl = env_get("LEX4_SM121_HC_CUTEDSL", "LEXICON_SM121_HC_CUTEDSL", "0") == "1"
    enable_qsa_sm120 = env_get("LEX4_SM121_QSA_TUNED", "LEXICON_SM121_QSA_TUNED", "0") == "1"
    enable_qsa_fp8 = env_get("LEX4_SM121_QSA_FP8", "LEXICON_SM121_QSA_FP8", "0") == "1"
    if not (enable_hc or enable_qsa_sm120 or enable_qsa_fp8):
        return

    try:
        from vllm.platforms import current_platform

        if not current_platform.is_device_capability_family(120):
            return
    except Exception:
        return

    armed: list[str] = []

    if enable_hc:
        enable_hc_i8 = env_get("LEX4_SM121_HC_I8", "LEXICON_SM121_HC_I8", "1") != "0"
        try:
            from vllm.models.qwen4_exp.nvidia import hyperconnection as _hc_mod
            from vllm.models.qwen4_exp.nvidia.ops import hc as _hc_ops

            if not getattr(_hc_mod.GatedResidual, "_lex4_sm121_hc_patched", False):
                _orig_up = _hc_mod.GatedResidual._up_gate_mix
                _hc_ext_box: list[Any] = [None]

                def _sm121_up_gate_mix(self_hc, lowrank, xn):
                    up_mod = self_hc.input_mix_weight_up
                    m = int(xn.shape[0])
                    if enable_hc_i8 and 1 <= m <= 16 and self_hc.hc_count == 4:
                        w_i8 = getattr(up_mod, "lex4_w_i8", None)
                        w_sc = getattr(up_mod, "lex4_w_sc", None)
                        if (
                            w_i8 is not None
                            and w_sc is not None
                            and int(w_i8.shape[1]) == 256
                            and lowrank.dtype == torch.bfloat16
                            and xn.dtype == torch.bfloat16
                        ):
                            ext = _hc_ext_box[0]
                            if ext is None:
                                from .blackwell_mma import get_blackwell_mma_ext

                                ext = get_blackwell_mma_ext()
                                _hc_ext_box[0] = ext
                            if hasattr(ext, "v45_hc_up_gate_mix_i8"):
                                h_dim = int(w_i8.shape[0]) // 4
                                lr_c = lowrank if lowrank.is_contiguous() else lowrank.contiguous()
                                xn_c = xn if xn.is_contiguous() else xn.contiguous()
                                out = torch.empty((m, h_dim), dtype=torch.bfloat16, device=xn.device)
                                ext.v45_hc_up_gate_mix_i8(lr_c, xn_c, w_i8, w_sc, out)
                                return out
                    w_bf16 = getattr(up_mod, "lex4_w_bf16", None)
                    if w_bf16 is None or w_bf16.numel() == 0:
                        w_bf16 = getattr(up_mod, "weight", None)
                    if w_bf16 is not None and w_bf16.numel() > 0 and w_bf16.dtype == torch.bfloat16:
                        if (
                            enable_hc_cutedsl
                            and 1 <= m <= 16
                            and _hc_ops.hc_up_gate_mix_small_m_supported(w_bf16, self_hc.hc_count)
                        ):
                            from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
                                hc_up_gate_mix_small_m,
                            )

                            return hc_up_gate_mix_small_m(lowrank, xn, w_bf16)
                        if m >= 17 and _hc_ops.hc_up_gate_mix_triton_supported(w_bf16, self_hc.hc_count):
                            return _hc_ops.hc_up_gate_mix_triton(lowrank, xn, w_bf16)
                    return _orig_up(self_hc, lowrank, xn)

                _hc_mod.GatedResidual._up_gate_mix = _sm121_up_gate_mix
                if env_get("LEX4_HC_FP8_PREFILL", "LEXICON_HC_FP8_PREFILL", "0") == "1":
                    from .hc_fast import hc_fp8_prefill_forward

                    _orig_hc_cam = _hc_mod.GatedResidual.combine_and_mix
                    _orig_hc_mix = _hc_mod.GatedResidual.mix

                    def _sm121_hc_combine_and_mix(self_hc, hidden_states, prev_block_output, prev_injection):
                        fast = hc_fp8_prefill_forward(
                            self_hc, hidden_states, prev_block_output, prev_injection, is_combine=True
                        )
                        if fast is not None:
                            return fast
                        return _orig_hc_cam(self_hc, hidden_states, prev_block_output, prev_injection)

                    def _sm121_hc_mix(self_hc, hidden_states):
                        fast = hc_fp8_prefill_forward(
                            self_hc, hidden_states, None, None, is_combine=False
                        )
                        if fast is not None:
                            return fast
                        return _orig_hc_mix(self_hc, hidden_states)

                    _hc_mod.GatedResidual.combine_and_mix = _sm121_hc_combine_and_mix
                    _hc_mod.GatedResidual.mix = _sm121_hc_mix
                    armed.append("hc_fp8_prefill")

                _hc_mod.GatedResidual._lex4_sm121_hc_patched = True
                armed.append(
                    ("hc_i8_m1_12+" if enable_hc_i8 else "")
                    + ("hc_cutedsl_m13_16+" if enable_hc_cutedsl else "")
                    + "hc_triton_m17+"
                )
        except Exception as exc:
            print(f"[lexicon_v4] WARNING: SM121 HC fused hook skipped: {exc}", flush=True)

    if enable_qsa_sm120:
        try:
            from vllm.models.qwen4_exp.nvidia.ops import qsa as _qsa_ops

            if not getattr(_qsa_ops, "_lex4_sm121_patched", False):
                _qsa_ops._is_sm120 = lambda: current_platform.is_device_capability_family(120)
                _qsa_ops._lex4_sm121_patched = True
                armed.append("qsa_sm120_cfg")
        except Exception as exc:
            print(f"[lexicon_v4] WARNING: SM121 QSA config hook skipped: {exc}", flush=True)

    if enable_qsa_fp8:
        try:
            from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8 as _qsa_fp8_ops
            from ..physics import get_active_plan

            if not getattr(_qsa_fp8_ops, "_lex4_sm121_patched", False):
                _qsa_fp8_ops._is_sm100_family = lambda: (
                    current_platform.is_device_capability_family(100)
                    or current_platform.is_device_capability_family(120)
                )
                # Derive FP8 QSA prefill tile from the active GPU's SMEM capacity (e.g. 101 KB
                # SMEM on GB10/RTX 5090 -> bn=16, nw=2, stages=3, fused=True; 228 KB on B200/GB300
                # -> bn=64, nw=4, stages=5, fused=False).
                _bn, _sp, _nw, _st, _fused, _pdl = get_active_plan().qsa_fp8_prefill_tile
                _orig_sel = _qsa_fp8_ops._select_decode_config
                _qsa_fp8_ops._DECODE_DEFAULT_CONFIG = (_bn, _sp, _st, _fused)

                def _sm121_select_decode_config(base_programs: int, selection_width: int):
                    if base_programs > 640:
                        return (_bn, (selection_width + _bn - 1) // _bn, _sp, _nw, _st, _fused, _pdl)
                    return _orig_sel(base_programs, selection_width)

                _qsa_fp8_ops._select_decode_config = _sm121_select_decode_config
                if env_get("LEX4_QSA_GROUPED_PREFILL", "LEXICON_QSA_GROUPED_PREFILL", "0") == "1":
                    from .qsa_grouped import qsa_grouped_fp8_prefill

                    _orig_qsa_decode = _qsa_fp8_ops.qsa_sparse_paged_decode

                    def _sm121_qsa_decode_or_grouped(
                        q, k_cache, v_cache, block_ids, positions, block_table, token_to_req,
                        out, output_gate, softmax_scale, output_scale, compress_ratio,
                    ):
                        return qsa_grouped_fp8_prefill(
                            q, k_cache, v_cache, block_ids, positions, block_table, token_to_req,
                            out, output_gate, softmax_scale, output_scale, compress_ratio,
                            fallback_fn=_orig_qsa_decode,
                        )

                    _qsa_fp8_ops.qsa_sparse_paged_decode = _sm121_qsa_decode_or_grouped
                    armed.append("qsa_grouped_g8_fp8")
                _qsa_fp8_ops._lex4_sm121_patched = True
                armed.append(f"qsa_fp8_sm121_bn{_bn}_st{_st}")
        except Exception as exc:
            print(f"[lexicon_v4] WARNING: SM121 QSA FP8 hook skipped: {exc}", flush=True)

    if armed:
        print(f"[lexicon_v4] SM121a Qwen4 fast hooks armed: {', '.join(armed)}", flush=True)


def _install_decode_qlen_capture_hook() -> None:
    """Propagate exact uniform speculative decode query length into FULL CUDA graph captures.

    During `ModelCudaGraphManager.capture`, each `CUDAGraphMode.FULL` descriptor with a non-None
    `uniform_token_count = q` is guaranteed by vLLM's `_is_compatible` dispatch contract to only
    replay uniform decode batches where token `t % q == 0` is an exact anchor token and
    `t % q != 0` are speculative draft tokens. Varlen, piecewise, and prefill graphs see `q = 1`
    (100% exact top-k). Zero per-step runtime overhead after graph capture.
    """
    try:
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu import cudagraph_utils as _cgu
        from .runtime import set_active_decode_qlen
    except Exception:
        return

    _mgr_base = _cgu.CudaGraphManager
    _mgr_model = _cgu.ModelCudaGraphManager
    if getattr(_mgr_base, "_lex4_qlen_capture", False):
        return

    _orig_cap = _mgr_base.capture

    def _v4_qlen_capture(self, create_forward_fn, *args, **kwargs):
        if not isinstance(self, _mgr_model):
            return _orig_cap(self, create_forward_fn, *args, **kwargs)

        captured_freeride: list[tuple[int, int]] = []
        keep_k = int(os.environ.get("LEX4_FREE_RIDE_KEEP_K", "0") or "0")
        ee_tau = float(os.environ.get("LEX4_EARLY_EXIT_TAU", "0") or "0")
        pw_qlen = int(os.environ.get("LEX4_FREE_RIDE_PIECEWISE_QLEN", "0") or "0")

        def _wrapped_create(desc, warmup):
            is_full_spec = (
                desc.cg_mode == CUDAGraphMode.FULL
                and desc.uniform_token_count is not None
                and int(desc.uniform_token_count) >= 2
            )
            is_pw_spec = (
                pw_qlen >= 2
                and desc.cg_mode == CUDAGraphMode.PIECEWISE
                and int(desc.num_tokens) == pw_qlen
            )
            qlen = int(desc.uniform_token_count) if is_full_spec else (pw_qlen if is_pw_spec else 1)
            if (is_full_spec or is_pw_spec) and not warmup and (keep_k > 0 or ee_tau > 0.0):
                captured_freeride.append((int(desc.num_tokens), qlen))
            fn = create_forward_fn(desc, warmup)

            def _wrapped_fwd(cg_mode):
                prev = set_active_decode_qlen(qlen if (is_full_spec or is_pw_spec) else 1)
                try:
                    return fn(cg_mode)
                finally:
                    set_active_decode_qlen(prev)

            return _wrapped_fwd

        res = _orig_cap(self, _wrapped_create, *args, **kwargs)
        if (keep_k > 0 or ee_tau > 0.0) and captured_freeride:
            prot_layers = sorted(
                rtl.layer_index
                for rtl, _ in _STATE.get("all_routers", ())
                if rtl._is_freeride_protected()
            )
            max_tw = os.environ.get("LEX4_FREE_RIDE_MAX_TAIL_W", "1.0")
            renorm = os.environ.get("LEX4_FREE_RIDE_RENORM", "0")
            print(
                f"[lexicon_v4] v46 decode packer captured on {len(captured_freeride)} FULL spec graphs "
                f"(keep_k={keep_k}, ee_tau={ee_tau}, max_tail_w={max_tw}, renorm={renorm}, "
                f"protected_layers={prot_layers}, sample_shapes={captured_freeride[:8]})",
                flush=True,
            )
        return res

    _mgr_base.capture = _v4_qlen_capture
    _mgr_base._lex4_qlen_capture = True


def register():
    """vLLM general plugin entry point: transparently route `.lex4` MoE layers to LexiconV4MoEMethod."""
    flag = env_opt("LEX4_ENABLED", "LEXICON_V4")
    if flag == "0":
        return None
    if flag is not None and flag != "1":
        raise ValueError(f"LEX4_ENABLED / LEXICON_V4 must be '1' or '0', got {flag!r}")

    # Physics-driven zero-env-var auto-planner (respects every explicit LEX4_* override; opt-out: LEX4_AUTO_PLAN=0).
    from ..physics import apply_auto_plan_to_env

    _plan = apply_auto_plan_to_env()
    if _plan is not None:
        print(f"[lexicon_v4] physics planner armed {_plan.summary_line()}", flush=True)

    _install_sm121_cake_qsa_nvfp4_hook()
    _install_sm121_qwen4_fast_hooks()
    _install_qwen4_dflash_hooks()
    _install_decode_qlen_capture_hook()

    from . import early_exit

    early_exit.install_hooks(_STATE)

    from . import w8a16_dense

    w8a16_dense.install_post_load_hooks()

    if env_get("LEX4_THINK_CTRL", "LEXICON_V4_THINK_CTRL", "") == "1":
        from . import think_ctrl

        think_ctrl.install_hooks()

    if env_get("LEX4_ADAPT_GEAR", "LEXICON_ADAPT_GEAR", "") == "1":
        from .. import adapt_gear

        try:
            adapt_gear.patch()
            _has_acc_ctrl = True
        except ImportError:
            _has_acc_ctrl = False

        if _has_acc_ctrl:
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
        else:
            # Modern vLLM dynamic_sd_lookup single-stream 2-gear controller (uses already-captured d=low/high graphs!)
            try:
                from vllm.v1.core.sched import scheduler as _sched_mod

                if not getattr(_sched_mod.Scheduler, "_lex4_dyn_gear_hook", False):
                    _cfg = adapt_gear.read_config()
                    _win = int(env_get("LEX4_ADAPT_WINDOW", "LEXICON_ADAPT_WINDOW", "12"))
                    _orig_ufo = _sched_mod.Scheduler.update_from_output

                    def _v4_dyn_gear_ufo(self_sched, scheduler_output, model_runner_output, *a, **kw):
                        res = _orig_ufo(self_sched, scheduler_output, model_runner_output, *a, **kw)
                        lut = getattr(self_sched, "dynamic_sd_lookup", None)
                        max_spec = int(getattr(self_sched, "num_spec_tokens", 0) or 0)
                        if lut is None and max_spec >= 2:
                            max_bs = max(4, int(getattr(getattr(self_sched, "scheduler_config", None), "max_num_seqs", 4) or 4))
                            high_init = min(_cfg["high"], max_spec)
                            lut = [high_init] * (max_bs + 1)
                            self_sched.dynamic_sd_lookup = lut
                        if lut is None or len(lut) < 2:
                            return res
                        st = getattr(self_sched, "_lex4_gear_st", None)
                        if st is None:
                            st = {"steps": 0, "drafts": 0, "dtok": 0, "acc": 0, "streak": 0, "req_id": None}
                            self_sched._lex4_gear_st = st
                        high_d = min(_cfg["high"], int(getattr(self_sched, "num_spec_tokens", _cfg["high"])))
                        low_d = min(_cfg["low"], high_d)
                        sched_toks = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
                        if len(sched_toks) != 1:
                            if lut[1] != high_d:
                                lut[1] = high_d
                            st["steps"] = st["drafts"] = st["dtok"] = st["acc"] = st["streak"] = 0
                            st["req_id"] = None
                            return res
                        only_rid = next(iter(sched_toks.keys()))
                        # Keep `exact` mode pinned at high_d so synchronous NVMe reads amortize across 5 tokens!
                        _req_obj = (getattr(self_sched, "requests", None) or {}).get(only_rid)
                        _sp_obj = getattr(_req_obj, "sampling_params", None) if _req_obj is not None else None
                        _xargs = getattr(_sp_obj, "extra_args", None) if _sp_obj is not None else None
                        if isinstance(_xargs, dict) and (_xargs.get("lex4_mode") == "exact" or _xargs.get("lexicon_mode") == "exact"):
                            if lut[1] != high_d:
                                lut[1] = high_d
                            st["steps"] = st["drafts"] = st["dtok"] = st["acc"] = st["streak"] = 0
                            st["req_id"] = only_rid
                            return res
                        if only_rid != st["req_id"] or getattr(scheduler_output, "scheduled_new_reqs", None):
                            lut[1] = high_d
                            st["steps"] = st["drafts"] = st["dtok"] = st["acc"] = st["streak"] = 0
                            st["req_id"] = only_rid
                            return res
                        # Harvest spec_decoding_stats from outputs dict
                        sd_stats = None
                        if isinstance(res, dict):
                            for eo in res.values():
                                ss = getattr(eo, "scheduler_stats", None)
                                sds = getattr(ss, "spec_decoding_stats", None) if ss is not None else None
                                if sds is not None and getattr(sds, "num_drafts", 0) > 0:
                                    sd_stats = sds
                                    break
                        if sd_stats is None:
                            return res
                        nd = int(sd_stats.num_drafts)
                        nt = int(sd_stats.num_draft_tokens)
                        na = int(sd_stats.num_accepted_tokens)
                        cur_d = int(lut[1])
                        if nd <= 0 or abs((nt / nd) - cur_d) > 0.25:
                            return res
                        st["steps"] += 1
                        st["drafts"] += nd
                        st["dtok"] += nt
                        st["acc"] += na
                        if st["steps"] >= _win:
                            mean_acc = st["acc"] / st["drafts"]
                            mean_dr = st["dtok"] / st["drafts"]
                            new_d, fill, new_streak = adapt_gear.next_gear_hysteresis(
                                cur_d, mean_acc, mean_dr, st["streak"],
                                low=low_d, high=high_d,
                                down_ratio=_cfg["down_ratio"], up_ratio=_cfg["up_ratio"],
                                down_instant=_cfg["down_instant"], up_instant=_cfg["up_instant"],
                                confirm_down=_cfg["confirm_down"], confirm_up=_cfg["confirm_up"],
                            )
                            st["streak"] = new_streak
                            st["steps"] = st["drafts"] = st["dtok"] = st["acc"] = 0
                            if new_d != cur_d:
                                lut[1] = new_d
                                print(
                                    f"[lex4_adapt_gear] single-stream shift {cur_d} -> {new_d} "
                                    f"(fill={100.0 * fill:.1f}%, acc={mean_acc:.2f}/{mean_dr:.2f})",
                                    flush=True,
                                )
                        return res

                    _sched_mod.Scheduler.update_from_output = _v4_dyn_gear_ufo
                    _sched_mod.Scheduler._lex4_dyn_gear_hook = True
                    print(
                        f"[lex4_adapt_gear] armed single-stream dynamic_sd_lookup controller "
                        f"(low={_cfg['low']}, high={_cfg['high']}, win={_win})",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[lex4_adapt_gear] WARNING: could not install dynamic_sd_lookup hook: {exc}", flush=True)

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

    def _get_method(layer, moe_config=None):
        if "method" not in made:
            made["method"] = _build_classes()[1]
        cfg = moe_config if moe_config is not None else layer.moe_config
        return made["method"](cfg)

    def _should_claim(layer, prefix: str) -> bool:
        if not isinstance(layer, RoutedExperts):
            return False
        idx = _extract_trunk_layer_index(prefix)
        if idx is None:
            return False
        cfg = get_current_vllm_config()
        model_path = str(cfg.model_config.model)
        layers = _get_manifest_layers(model_path)
        return bool(layers and idx in layers)

    patched = []

    # 1) Universal hook on RoutedExperts._get_quant_method (handles unquantized BF16 checkpoints
    #    where quant_config=None, e.g. Qwen/Qwen4-35B-A3B, as well as any future quant_config!)
    if hasattr(RoutedExperts, "_get_quant_method") and not getattr(RoutedExperts, "_lexicon_v4_qm", False):
        _orig_re_get_qm = RoutedExperts._get_quant_method
        _orig_re_sig = inspect.signature(_orig_re_get_qm)

        def _v4_re_get_quant_method(self, *args, **kwargs):
            try:
                bound = _orig_re_sig.bind(self, *args, **kwargs)
                bound.apply_defaults()
                prefix = str(bound.arguments.get("prefix", ""))
                moe_cfg = bound.arguments.get("moe_config", getattr(self, "moe_config", None))
            except Exception:
                prefix = str(kwargs.get("prefix", args[0] if args else ""))
                moe_cfg = kwargs.get("moe_config", getattr(self, "moe_config", None))
            if _should_claim(self, prefix):
                return _get_method(self, moe_config=moe_cfg)
            return _orig_re_get_qm(self, *args, **kwargs)

        RoutedExperts._get_quant_method = _v4_re_get_quant_method
        RoutedExperts._lexicon_v4_qm = True
        patched.append("RoutedExperts._get_quant_method")

    # 2) Legacy QuantizationConfig hooks (full backward compatibility for older vLLM builds)
    legacy_cfg_classes: list[Any] = [modelopt.ModelOptMixedPrecisionConfig, fp8.Fp8Config]
    try:
        from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

        legacy_cfg_classes.append(DeepseekV4FP8Config)
    except Exception:
        pass
    for cfg_cls in legacy_cfg_classes:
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

    from .engram_pager import install_engram_disk_hook
    from .mxfp8_gemv import install_mxfp8_decode_gemv_hooks
    from .ple_quant import install_ple_quant_hook
    from .v502_hooks import install_v502_hooks

    install_engram_disk_hook()
    install_mxfp8_decode_gemv_hooks()
    install_ple_quant_hook()
    install_v502_hooks()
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
                                and (
                                    (N <= 512 and K >= 256)
                                    or (N >= 1024 and K >= 256)
                                )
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
