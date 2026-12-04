"""Lexicon v4.3.6 — Zero-Training Thinking-Efficiency Controller (Opt-In).

Activated ONLY when `LEXICON_V4_THINK_CTRL=1` is set. Completely inert in default runs.

Implements two zero-extra-RAM, CUDA-graph-native, DFlash2-compatible mechanisms strictly
inside `<think>...</think>` (final answers after `</think>` and prefills are 100% untouched!):

  1. Arm A — Sampler-Level Reflection Suppression & Confidence-Gated Soft Exit:
       - `NoWait`: Smooth logit penalty on hesitation/self-doubt pivots (`Wait`, `Hmm`,
         `Actually`, `Alternatively`, `Hold`) once `think_tokens >= nowait_start_tokens`,
         stronger immediately after newline/paragraph boundaries.
       - Confidence-Gated Soft `</think>` Nudge: At paragraph/line boundaries after
         `nudge_start_tokens`, ONLY nudges `</think>` when the model's own logit margin
         `logits[</think>] - max(logits)` is already plausible (`> -close_margin_thr`),
         plus a gentle runaway-loop ramp above `runaway_start_tokens` so coding/math tasks
         never burn out `max_tokens` with empty content.

  2. Arm B — `Routes of Reasoning` (arXiv:2611.05919) Active MoE Router Steering:
       - In-place GPU bias flip (`router.e_score_correction_bias.copy_`) on the two
         state transitions (`<think>` entry and `</think>` exit) — 0.00 us per-step overhead,
         zero CUDA kernel recompile, 100% CUDA-graph-native across ALL 42 MoE layers!
       - Layer-selective weighting using 5-fold GroupKFold `cr_auroc[L]` so early syntax
         layers stay 100% untouched and only middle-upper cognitive-control layers are steered
         along execution-orthogonalized `v_ortho` (and optional `v_term`).

Runtime-reconfigurable via `LEXICON_V4_THINK_CTRL_CONFIG` JSON file (checked on each new
request) for clean multi-arm ablations in a single server boot.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

# GLM-5.3-Flash special & structural token IDs (auto-overridable via config for any model)
DEFAULT_THINK_OPEN_ID = 154841   # <think>
DEFAULT_THINK_CLOSE_ID = 154842  # </think>

# Single-token reflection/hesitation pivots verified against GLM-5.3-Flash tokenizer.json
DEFAULT_PIVOT_IDS = [
    14181,  # 'Wait'
    13815,  # ' Wait'
    3783,   # ' wait'
    11484,  # 'wait'
    79380,  # 'Hmm'
    87459,  # ' Hmm'
    86776,  # ' hmm'
    52246,  # 'Actually'
    33601,  # ' Actually'
    3520,   # ' actually'
    91243,  # 'Alternatively'
    38271,  # ' Alternatively'
    67890,  # ' alternatively'
    47135,  # 'Hold'
    22688,  # ' Hold'
    54027,  # ' WAIT'
    70496,  # 'WAIT'
]

# Line & paragraph boundary tokens verified against GLM-5.3-Flash tokenizer.json
DEFAULT_BOUNDARY_IDS = [
    198,   # '\n'
    271,   # '\n\n'
    382,   # '.\n\n'
    624,   # '.\n'
    340,   # ')\n'
    510,   # ':\n'
    921,   # ']\n'
    4894,  # '!\n'
    5267,  # '?\n'
]

DEFAULT_PARA_IDS = [
    271,  # '\n\n'
    382,  # '.\n\n'
]


class ThinkController:
    def __init__(self) -> None:
        self.installed = False
        self.config_path = os.environ.get("LEXICON_V4_THINK_CTRL_CONFIG", "").strip()
        self._config_mtime: float = -1.0

        self.cfg: dict[str, Any] = {
            "enabled": True,
            "think_open_id": DEFAULT_THINK_OPEN_ID,
            "think_close_id": DEFAULT_THINK_CLOSE_ID,
            # Arm A: NoWait reflection-pivot suppression
            "nowait_penalty": 0.0,            # penalty at boundary tokens (e.g. 4.5)
            "nowait_mid_penalty": 0.0,        # gentler penalty mid-sentence (e.g. 2.0)
            "nowait_start_tokens": 48,        # don't suppress early self-correction
            # Arm A: Confidence-gated soft </think> nudge + runaway guard
            "close_nudge_bonus": 0.0,         # additive logit boost on </think> when plausible (e.g. 3.5)
            "close_margin_thr": 5.5,          # only nudge if logits[</think>] - max(logits) > -thr
            "close_nudge_start_tokens": 96,   # min think tokens before soft nudge activates
            "close_para_only": False,         # if True, only nudge at \n\n / .\n\n (else any newline boundary)
            "runaway_start_tokens": 0,        # >0 enables gentle runaway guard ramp at \n\n (e.g. 850)
            "runaway_slope": 0.015,           # bonus per token above runaway_start_tokens (capped at +12)
            # Arm B: Routes of Reasoning active router steering
            "steer_file": os.environ.get("LEXICON_V4_STEER_FILE", "").strip(),
            "steer_vec": "v_ortho",           # "v_ortho" | "v_conc_vs_refl" | "v_term" | "v_blend"
            "steer_term_mix": 0.25,           # for "v_blend": (1-m)*v_ortho + m*v_term
            "steer_alpha": 0.0,               # 0.0 = off; try 0.04..0.25
            "steer_auroc_floor": 0.78,        # only steer layers with cr_auroc >= floor (0.0 = all layers)
            "steer_start_tokens": 24,         # wait N think tokens before turning steering on
        }

        # Per-request live state keyed by req_id
        self.req_state: dict[str, dict[str, Any]] = {}

        # Cached GPU index tensors (lazily placed on logits.device)
        self._dev_cache: dict[str, dict[str, torch.Tensor]] = {}

        # Registered MoE routers for Arm B in-place bias steering
        self._routers: list[tuple[int, Any, torch.Tensor, torch.Tensor]] = []  # (L, router, base_b, steered_b)
        self._steer_data: dict[str, Any] | None = None
        self._steer_loaded_path: str = ""
        self._steer_applied_sig: tuple[Any, ...] | None = None
        self._is_steered_now: bool = False

        # Telemetry counters
        self.stats: dict[str, int] = {
            "steer_on_flips": 0,
            "steer_off_flips": 0,
            "nowait_steps": 0,
            "nudge_hits": 0,
            "runaway_hits": 0,
        }

        self._load_env_defaults()
        self.maybe_reload_config(force=True)

    def _load_env_defaults(self) -> None:
        env = os.environ
        float_keys = [
            ("LEXICON_V4_NOWAIT_PENALTY", "nowait_penalty"),
            ("LEXICON_V4_NOWAIT_MID_PENALTY", "nowait_mid_penalty"),
            ("LEXICON_V4_CLOSE_NUDGE", "close_nudge_bonus"),
            ("LEXICON_V4_CLOSE_MARGIN_THR", "close_margin_thr"),
            ("LEXICON_V4_RUNAWAY_SLOPE", "runaway_slope"),
            ("LEXICON_V4_STEER_ALPHA", "steer_alpha"),
            ("LEXICON_V4_STEER_TERM_MIX", "steer_term_mix"),
            ("LEXICON_V4_STEER_AUROC_FLOOR", "steer_auroc_floor"),
        ]
        int_keys = [
            ("LEXICON_V4_NOWAIT_START", "nowait_start_tokens"),
            ("LEXICON_V4_CLOSE_NUDGE_START", "close_nudge_start_tokens"),
            ("LEXICON_V4_RUNAWAY_START", "runaway_start_tokens"),
            ("LEXICON_V4_STEER_START", "steer_start_tokens"),
        ]
        for ek, ck in float_keys:
            if ek in env and env[ek] != "":
                self.cfg[ck] = float(env[ek])
        for ek, ck in int_keys:
            if ek in env and env[ek] != "":
                self.cfg[ck] = int(env[ek])
        if env.get("LEXICON_V4_STEER_VEC"):
            self.cfg["steer_vec"] = env["LEXICON_V4_STEER_VEC"].strip()

    def maybe_reload_config(self, force: bool = False) -> None:
        if not self.config_path:
            return
        p = Path(self.config_path)
        if not p.exists():
            return
        try:
            mt = p.stat().st_mtime
            if not force and mt == self._config_mtime:
                return
            data = json.loads(p.read_text())
            if isinstance(data, dict):
                self.cfg.update(data)
            self._config_mtime = mt
            self._rebuild_steered_biases()
            print(
                f"[lexicon_v4.think_ctrl] reloaded config {p}: "
                f"enabled={self.cfg['enabled']} nowait={self.cfg['nowait_penalty']}/{self.cfg['nowait_mid_penalty']} "
                f"nudge={self.cfg['close_nudge_bonus']}(thr={self.cfg['close_margin_thr']}) "
                f"runaway={self.cfg['runaway_start_tokens']} "
                f"steer={self.cfg['steer_vec']}@{self.cfg['steer_alpha']}(floor={self.cfg['steer_auroc_floor']})",
                flush=True,
            )
        except Exception as exc:
            print(f"[lexicon_v4.think_ctrl] config reload failed ({p}): {exc}", flush=True)

    def register_routers(self, all_routers: list[tuple[Any, Any]]) -> None:
        """Register all MoE layer routers once at model load for zero-overhead Arm B bias steering."""
        self._routers.clear()
        for rtl, rtr in all_routers:
            if rtr is None:
                continue
            b = getattr(rtr, "e_score_correction_bias", None)
            if b is None or not isinstance(b, torch.Tensor):
                continue
            base_b = b.detach().clone()
            steered_b = base_b.clone()
            self._routers.append((int(rtl.layer_index), rtr, base_b, steered_b))
        self._routers.sort(key=lambda x: x[0])
        self._steer_applied_sig = None
        self._is_steered_now = False
        self._rebuild_steered_biases()
        print(f"[lexicon_v4.think_ctrl] registered {len(self._routers)} MoE routers for zero-overhead steering", flush=True)

    def _rebuild_steered_biases(self) -> None:
        if not self._routers:
            return
        sfile = str(self.cfg.get("steer_file") or "").strip()
        alpha = float(self.cfg.get("steer_alpha", 0.0))
        vec_name = str(self.cfg.get("steer_vec", "v_ortho"))
        term_mix = float(self.cfg.get("steer_term_mix", 0.25))
        floor = float(self.cfg.get("steer_auroc_floor", 0.78))
        sig = (sfile, alpha, vec_name, term_mix, floor)
        if sig == self._steer_applied_sig:
            return

        # Always restore clean base bias before updating steered buffers
        self.set_router_steered(False)
        if not sfile or alpha == 0.0 or not Path(sfile).exists():
            for _, _, base_b, steered_b in self._routers:
                steered_b.copy_(base_b)
            self._steer_applied_sig = sig
            return

        if self._steer_data is None or self._steer_loaded_path != sfile:
            self._steer_data = torch.load(sfile, map_location="cpu", weights_only=False)
            self._steer_loaded_path = sfile

        sd = self._steer_data
        l_ids = [int(x) for x in sd["layer_ids"]]
        l_to_row = {L: i for i, L in enumerate(l_ids)}
        cr_auroc = sd["cr_auroc"].float()
        tm_auroc = sd["tm_auroc"].float()

        if vec_name == "v_blend":
            v_mat = (1.0 - term_mix) * sd["v_ortho"].float() + term_mix * sd["v_term"].float()
            v_mat = v_mat / v_mat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            auroc_vec = 0.5 * (cr_auroc + tm_auroc)
        elif vec_name == "v_term":
            v_mat = sd["v_term"].float()
            auroc_vec = tm_auroc
        elif vec_name == "v_conc_vs_refl":
            v_mat = sd["v_conc_vs_refl"].float()
            auroc_vec = cr_auroc
        else:
            v_mat = sd["v_ortho"].float()
            auroc_vec = cr_auroc

        active_layers = 0
        for L, _, base_b, steered_b in self._routers:
            row = l_to_row.get(L)
            if row is None:
                steered_b.copy_(base_b)
                continue
            auc = float(auroc_vec[row].item())
            if floor > 0.0:
                if auc < floor:
                    w_l = 0.0
                else:
                    # Smooth ramp from 0.25 at floor to 1.0 at auc >= min(0.95, floor + 0.15)
                    span = max(0.05, min(0.95, floor + 0.15) - floor)
                    w_l = 0.25 + 0.75 * min(1.0, (auc - floor) / span)
            else:
                w_l = 1.0
            if w_l > 0.0:
                active_layers += 1
                delta = (alpha * w_l) * v_mat[row].to(device=base_b.device, dtype=base_b.dtype)
                steered_b.copy_(base_b + delta)
            else:
                steered_b.copy_(base_b)
        self._steer_applied_sig = sig
        print(
            f"[lexicon_v4.think_ctrl] built steered biases: vec={vec_name} alpha={alpha:.4f} "
            f"floor={floor:.2f} active_layers={active_layers}/{len(self._routers)}",
            flush=True,
        )

    def set_router_steered(self, want_steered: bool) -> None:
        if not self._routers or want_steered == self._is_steered_now:
            return
        with torch.no_grad():
            if want_steered:
                for _, rtr, _, steered_b in self._routers:
                    rtr.e_score_correction_bias.copy_(steered_b, non_blocking=True)
                self.stats["steer_on_flips"] += 1
            else:
                for _, rtr, base_b, _ in self._routers:
                    rtr.e_score_correction_bias.copy_(base_b, non_blocking=True)
                self.stats["steer_off_flips"] += 1
        self._is_steered_now = want_steered

    def _get_dev_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = str(device)
        d = self._dev_cache.get(key)
        if d is None:
            d = {
                "pivots": torch.tensor(DEFAULT_PIVOT_IDS, dtype=torch.long, device=device),
                "boundaries": torch.tensor(DEFAULT_BOUNDARY_IDS, dtype=torch.long, device=device),
                "paras": torch.tensor(DEFAULT_PARA_IDS, dtype=torch.long, device=device),
            }
            self._dev_cache[key] = d
        return d

    def on_add_request(self, req_id: str, all_token_ids: list[int]) -> None:
        self.maybe_reload_config()
        open_id = int(self.cfg["think_open_id"])
        close_id = int(self.cfg["think_close_id"])
        # Determine whether prompt ends inside an open <think> block
        in_think = False
        tail = all_token_ids[-64:] if len(all_token_ids) > 64 else all_token_ids
        for tid in tail:
            if tid == open_id:
                in_think = True
            elif tid == close_id:
                in_think = False
        self.req_state[req_id] = {
            "in_think": in_think,
            "think_tokens": 0,
            "prefill_done": False,
        }

    def on_remove_request(self, req_id: str) -> None:
        self.req_state.pop(req_id, None)
        if not self.req_state:
            self.set_router_steered(False)

    def on_sampled_tokens(self, req_ids: list[str], sampled_token_ids: list[list[int]]) -> None:
        open_id = int(self.cfg["think_open_id"])
        close_id = int(self.cfg["think_close_id"])
        for req_id, toks in zip(req_ids, sampled_token_ids):
            st = self.req_state.get(req_id)
            if st is None:
                continue
            st["prefill_done"] = True
            for tid in toks:
                if tid == open_id:
                    st["in_think"] = True
                elif tid == close_id:
                    st["in_think"] = False
                elif st["in_think"]:
                    st["think_tokens"] += 1

    def on_before_execute_model(self, scheduler_output, dummy_run: bool) -> None:
        if dummy_run or not self.cfg.get("enabled", True) or float(self.cfg.get("steer_alpha", 0.0)) == 0.0:
            self.set_router_steered(False)
            return
        if scheduler_output is None or scheduler_output.total_num_scheduled_tokens == 0:
            self.set_router_steered(False)
            return
        sched = scheduler_output.num_scheduled_tokens
        if not sched:
            self.set_router_steered(False)
            return
        # Conservative & 100% safe: steer ONLY on decode steps where EVERY active request is
        # past prefill, currently inside <think>, and past `steer_start_tokens`!
        start_tok = int(self.cfg.get("steer_start_tokens", 24))
        want = True
        for req_id, n_tok in sched.items():
            st = self.req_state.get(req_id)
            if st is None or (not st["prefill_done"]) or (not st["in_think"]) or n_tok > 16:
                want = False
                break
            if st["think_tokens"] < start_tok:
                want = False
                break
        self.set_router_steered(want)

    def apply_logits_inplace(self, logits: torch.Tensor, input_batch) -> None:
        """Apply Arm A (NoWait + Confidence-Gated Soft </think> Nudge + Runaway Guard) in-place."""
        if not self.cfg.get("enabled", True):
            return
        nowait_p = float(self.cfg.get("nowait_penalty", 0.0))
        nowait_mid = float(self.cfg.get("nowait_mid_penalty", 0.0))
        nudge_b = float(self.cfg.get("close_nudge_bonus", 0.0))
        runaway_s = int(self.cfg.get("runaway_start_tokens", 0))
        if nowait_p == 0.0 and nowait_mid == 0.0 and nudge_b == 0.0 and runaway_s <= 0:
            return
        if input_batch is None or input_batch.num_reqs == 0 or logits.numel() == 0:
            return

        close_id = int(self.cfg["think_close_id"])
        if close_id >= logits.shape[-1]:
            return

        nowait_start = int(self.cfg.get("nowait_start_tokens", 48))
        nudge_start = int(self.cfg.get("close_nudge_start_tokens", 96))
        margin_thr = float(self.cfg.get("close_margin_thr", 5.5))
        para_only = bool(self.cfg.get("close_para_only", False))
        runaway_slope = float(self.cfg.get("runaway_slope", 0.015))

        dt = self._get_dev_tensors(logits.device)
        pivots = dt["pivots"]
        boundaries = dt["boundaries"]
        paras = dt["paras"]

        # Exact preceding token ID for EVERY logit row (including all DFlash2 draft positions!)
        prev_all = input_batch.input_ids[input_batch.logits_indices]
        cu = input_batch.cu_num_logits_np
        is_pref = input_batch.is_prefilling_np

        for r_i, req_id in enumerate(input_batch.req_ids):
            if is_pref[r_i]:
                continue
            st = self.req_state.get(req_id)
            if st is None or not st["in_think"]:
                continue
            lo = int(cu[r_i])
            hi = int(cu[r_i + 1])
            if hi <= lo:
                continue
            t_toks = int(st["think_tokens"])
            row_logits = logits[lo:hi]         # [m, V]
            prev_toks = prev_all[lo:hi]        # [m]

            # Mask out any speculative verification positions AFTER a drafted </think> token (0 CPU sync!)
            closed_prefix = (prev_toks == close_id).cumsum(dim=0) > 0
            in_think_mask = ~closed_prefix     # [m] bool
            is_bnd = torch.isin(prev_toks, boundaries) & in_think_mask
            is_para = torch.isin(prev_toks, paras) & in_think_mask

            # 1. NoWait reflection-pivot suppression
            if (nowait_p > 0.0 or nowait_mid > 0.0) and t_toks >= nowait_start:
                # Per-row penalty: stronger at line/paragraph boundaries, gentler mid-sentence
                pen = torch.where(
                    is_bnd,
                    torch.full((hi - lo,), nowait_p, dtype=row_logits.dtype, device=row_logits.device),
                    torch.where(
                        in_think_mask,
                        torch.full((hi - lo,), nowait_mid, dtype=row_logits.dtype, device=row_logits.device),
                        torch.zeros((hi - lo,), dtype=row_logits.dtype, device=row_logits.device),
                    ),
                )
                row_logits[:, pivots] -= pen.unsqueeze(-1)
                self.stats["nowait_steps"] += 1

            # 2. Confidence-gated soft </think> nudge + runaway guard
            nudge_mask = is_para if para_only else is_bnd
            do_nudge = (nudge_b > 0.0 and t_toks >= nudge_start)
            do_runaway = (runaway_s > 0 and t_toks >= runaway_s)
            if do_nudge or do_runaway:
                bonus = torch.zeros((hi - lo,), dtype=row_logits.dtype, device=row_logits.device)
                if do_nudge:
                    max_l = row_logits.max(dim=-1).values
                    margin = row_logits[:, close_id] - max_l
                    plausible = nudge_mask & (margin > -margin_thr)
                    bonus = bonus + torch.where(plausible, torch.full_like(bonus, nudge_b), torch.zeros_like(bonus))
                    self.stats["nudge_hits"] += 1
                if do_runaway:
                    ramp = min(12.0, runaway_slope * float(t_toks - runaway_s))
                    # At paragraph boundaries, ramp smoothly so runaway loops always close cleanly!
                    bonus = bonus + torch.where(is_para, torch.full_like(bonus, ramp), torch.zeros_like(bonus))
                    # Above runaway_s + 500, also apply at any newline boundary
                    if t_toks >= runaway_s + 500:
                        bonus = bonus + torch.where(is_bnd & (~is_para), torch.full_like(bonus, ramp * 0.5), torch.zeros_like(bonus))
                    self.stats["runaway_hits"] += 1
                row_logits[:, close_id] += bonus


_CONTROLLER: ThinkController | None = None


def get_controller() -> ThinkController:
    global _CONTROLLER
    if _CONTROLLER is None:
        _CONTROLLER = ThinkController()
    return _CONTROLLER


def install_hooks() -> ThinkController:
    """Install lightweight vLLM V1 hooks (RequestState, AsyncOutput, GPUModelRunner, Sampler, RejectionSampler)."""
    ctrl = get_controller()
    if ctrl.installed:
        return ctrl

    from vllm.v1.worker.gpu.async_utils import AsyncOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from vllm.v1.worker.gpu.states import RequestState

    if not getattr(RequestState, "_lexicon_think_ctrl", False):
        _orig_add = RequestState.add_request
        _orig_rem = RequestState.remove_request

        def _wrapped_add(self, *args, **kwargs):
            req_id = kwargs.get("req_id", args[0] if len(args) > 0 else None)
            all_toks = kwargs.get("all_token_ids", args[2] if len(args) > 2 else None)
            if req_id is not None and all_toks is not None:
                ctrl.on_add_request(req_id, all_toks)
            return _orig_add(self, *args, **kwargs)

        def _wrapped_rem(self, req_id, *args, **kwargs):
            ctrl.on_remove_request(req_id)
            return _orig_rem(self, req_id, *args, **kwargs)

        RequestState.add_request = _wrapped_add
        RequestState.remove_request = _wrapped_rem
        RequestState._lexicon_think_ctrl = True

    if not getattr(AsyncOutput, "_lexicon_think_ctrl", False):
        _orig_get_out = AsyncOutput.get_output

        def _wrapped_get_out(self):
            out = _orig_get_out(self)
            if out is not None and out.sampled_token_ids is not None:
                ctrl.on_sampled_tokens(out.req_ids, out.sampled_token_ids)
            return out

        AsyncOutput.get_output = _wrapped_get_out
        AsyncOutput._lexicon_think_ctrl = True

    if not getattr(GPUModelRunner, "_lexicon_think_ctrl", False):
        _orig_exec = GPUModelRunner.execute_model

        def _wrapped_exec(self, *args, **kwargs):
            sched_out = kwargs.get("scheduler_output", args[0] if len(args) > 0 else None)
            dummy_run = bool(kwargs.get("dummy_run", args[2] if len(args) > 2 else False))
            ctrl.on_before_execute_model(sched_out, dummy_run)
            return _orig_exec(self, *args, **kwargs)

        GPUModelRunner.execute_model = _wrapped_exec
        GPUModelRunner._lexicon_think_ctrl = True

    if not getattr(Sampler, "_lexicon_think_ctrl", False):
        _orig_samp = Sampler.__call__

        def _wrapped_samp(self, logits, input_batch, *args, **kwargs):
            ctrl.apply_logits_inplace(logits, input_batch)
            return _orig_samp(self, logits, input_batch, *args, **kwargs)

        Sampler.__call__ = _wrapped_samp
        Sampler._lexicon_think_ctrl = True

    if not getattr(RejectionSampler, "_lexicon_think_ctrl", False):
        _orig_rej = RejectionSampler.__call__

        def _wrapped_rej(self, logits, input_batch, *args, **kwargs):
            ctrl.apply_logits_inplace(logits, input_batch)
            return _orig_rej(self, logits, input_batch, *args, **kwargs)

        RejectionSampler.__call__ = _wrapped_rej
        RejectionSampler._lexicon_think_ctrl = True

    ctrl.installed = True
    print("[lexicon_v4.think_ctrl] installed zero-sync DFlash2/CUDA-graph thinking controller hooks!", flush=True)
    return ctrl
