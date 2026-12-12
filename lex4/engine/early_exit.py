"""100% Mathematically Lossless Zero-Sync Speculative MoE Early-Exit (`alive_mask`) & Telemetry.

Bypasses attention-backend uniform-query-length constraints (e.g. Qwen4 `PleShortConvAttentionBackend`)
by leaving the captured FULL CUDA graph geometry untouched while zeroing `ws.alive_mask_buf[r]` for
doomed speculative suffix rows before graph replay:
  1. Every surviving row `0 .. r2 - 1` runs 100% EXACT `top_k` across ALL 40 MoE layers ->
     **0.000000 KL divergence**, bit-identical target logits.
  2. Every doomed suffix row `r2 .. qlen - 1` skips ALL routed MoE weight loads across ALL 40 layers
     inside `v46_pack_decode_groups_freeride(..., keep_k=0, alive_mask=ws.alive_mask_buf)`.
  3. Right before `RejectionSampler._verify_in_chunks`, dead suffix rows are masked to `-1` in
     `draft_sampled` on GPU (zero CPU sync), causing vLLM's native rejection sampler to stop cleanly
     at `r2 - 1` and sample the exact bonus token from 100%-exact `target_logits[r2 - 1]` — and
     rolling back KV / GDN / PLE / drafter state identically to a normal rejection.

Controls (all opt-in, zero overhead when disabled):
  - `LEX4_EARLY_EXIT_TAU`        : Cumulative (or per-step) DFlash2 survival threshold in `(0, 1)`.
                                   Default `0.0` (disabled).
  - `LEX4_EARLY_EXIT_MODE`       : `cum` (default, `cumprod(p_top1) >= tau`) or `step` (first `p_top1 < tau`).
  - `LEX4_EARLY_EXIT_MIN_DRAFTS` : Minimum draft tokens always kept alive per request (default `0`).
  - `LEX4_EARLY_EXIT_LOG`        : Optional `.pt` output path to record live `(scores, p_top1, cum_p,
                                   h15, input_ids, num_accepted, qlen)` for offline AUROC / Layer-15
                                   probe calibration (zero overhead when unset).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

_EE_STATE: dict[str, Any] = {
    "hooked": False,
    "tau": 0.0,
    "mode": "cum",
    "min_drafts": 0,
    "log_path": "",
    "max_reqs": 0,
    "num_steps": 0,
    "req_p": None,
    "req_cum_p": None,
    "req_valid": None,
    "req_scores": None,
    "last_input_batch": None,
    "active_logits_n": 0,
    "active_ws": None,
    "l15_buf": None,
    "log_records": [],
    "log_steps": 0,
    "total_steps": 0,
    "total_draft_slots": 0,
    "killed_draft_slots": 0,
}


def _ensure_tables(max_reqs: int, num_steps: int, device: torch.device) -> None:
    st = _EE_STATE
    if st["req_p"] is not None and st["max_reqs"] >= max_reqs and st["num_steps"] >= num_steps:
        return
    mr = max(int(max_reqs), 32)
    ns = max(int(num_steps), 8)
    st["max_reqs"] = mr
    st["num_steps"] = ns
    st["req_p"] = torch.ones((mr, ns), dtype=torch.float32, device=device)
    st["req_cum_p"] = torch.ones((mr, ns), dtype=torch.float32, device=device)
    st["req_valid"] = torch.zeros((mr,), dtype=torch.bool, device=device)
    if st["log_path"]:
        st["req_scores"] = torch.zeros((mr, ns, 16), dtype=torch.float32, device=device)


def _get_workspace(vllm_plugin_state: dict[str, Any]):
    ws = _EE_STATE.get("active_ws")
    if ws is not None:
        return ws
    wss = vllm_plugin_state.get("workspaces") or {}
    if wss:
        ws = next(iter(wss.values()))
        _EE_STATE["active_ws"] = ws
        return ws
    return None


def _flush_log(force: bool = False) -> None:
    log_path = _EE_STATE.get("log_path") or ""
    recs = _EE_STATE["log_records"]
    if not log_path or not recs:
        return
    if not force and len(recs) < 256:
        return
    out_p = Path(log_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save({"records": recs}, tmp_p)
    tmp_p.rename(out_p)


def install_hooks(plugin_state: dict[str, Any]) -> None:
    """Install lossless DFlash2 early-exit survival pruning and/or telemetry hooks."""
    tau = float(os.environ.get("LEX4_EARLY_EXIT_TAU", "0") or "0")
    log_path = (os.environ.get("LEX4_EARLY_EXIT_LOG") or "").strip()
    if tau <= 0.0 and not log_path:
        return
    if _EE_STATE["hooked"]:
        return

    mode = (os.environ.get("LEX4_EARLY_EXIT_MODE", "cum") or "cum").strip().lower()
    min_drafts = max(0, int(os.environ.get("LEX4_EARLY_EXIT_MIN_DRAFTS", "0") or "0"))
    max_t = int(os.environ.get("LEX4_EARLY_EXIT_MAX_T", "16") or "16")
    _EE_STATE["tau"] = tau
    _EE_STATE["mode"] = mode
    _EE_STATE["min_drafts"] = min_drafts
    _EE_STATE["max_t"] = max_t
    _EE_STATE["log_path"] = log_path

    try:
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu import cudagraph_utils as _cgu
        from vllm.v1.worker.gpu import model_runner as _mr
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as _rs
        from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as _df2
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: early_exit hooks skipped: {exc}", flush=True)
        return

    # 1) Hook DFlash2Speculator.propose to capture realized candidate top-1 survival probabilities
    _orig_propose = _df2.DFlash2Speculator.propose

    def _ee_propose(self_spec, input_batch, *args, **kwargs):
        res = _orig_propose(self_spec, input_batch, *args, **kwargs)
        dummy_run = bool(kwargs.get("dummy_run", False))
        is_profile = bool(kwargs.get("is_profile", False))
        if dummy_run or is_profile or torch.cuda.is_current_stream_capturing():
            return res
        num_reqs = int(getattr(input_batch, "num_reqs", 0))
        if num_reqs <= 0:
            return res
        cs = getattr(self_spec, "candidate_sampler", None)
        if cs is None or getattr(cs, "scores", None) is None:
            return res
        num_spec = kwargs.get("num_speculative_tokens")
        n_steps = int(self_spec.num_speculative_steps)
        dev = cs.scores.device
        _ensure_tables(int(self_spec.max_num_reqs), n_steps, dev)
        idx = input_batch.idx_mapping[:num_reqs]
        if num_spec is not None and int(num_spec) == 0:
            _EE_STATE["req_p"][idx, :n_steps] = 1.0
            _EE_STATE["req_cum_p"][idx, :n_steps] = 1.0
            _EE_STATE["req_valid"][idx] = False
            return res
        scores = cs.scores[:num_reqs, :n_steps]  # [B, d, K]
        probs = torch.softmax(scores, dim=-1).amax(dim=-1)  # [B, d]
        if mode == "cum" or log_path:
            _EE_STATE["req_cum_p"][idx, :n_steps] = torch.cumprod(probs, dim=-1)
        if mode == "step" or log_path:
            _EE_STATE["req_p"][idx, :n_steps] = probs
        _EE_STATE["req_valid"][idx] = True
        if _EE_STATE["req_scores"] is not None and scores.shape[-1] == 16:
            _EE_STATE["req_scores"][idx, :n_steps] = scores
        return res

    _df2.DFlash2Speculator.propose = _ee_propose

    # 2) Hook GPUModelRunner.add_requests to reset fresh request slots to all-alive
    _orig_add_reqs = _mr.GPUModelRunner.add_requests

    def _ee_add_requests(self_mr, scheduler_output, *args, **kwargs):
        res = _orig_add_reqs(self_mr, scheduler_output, *args, **kwargs)
        if _EE_STATE["req_valid"] is not None:
            r2i = getattr(getattr(self_mr, "req_states", None), "req_id_to_index", None)
            if r2i:
                new_indices = []
                for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
                    ri = r2i.get(new_req.req_id)
                    if ri is not None and ri < _EE_STATE["max_reqs"]:
                        new_indices.append(int(ri))
                if new_indices:
                    t_idx = torch.tensor(new_indices, dtype=torch.long, device=_EE_STATE["req_valid"].device)
                    _EE_STATE["req_p"][t_idx] = 1.0
                    _EE_STATE["req_cum_p"][t_idx] = 1.0
                    _EE_STATE["req_valid"][t_idx] = False
        return res

    _mr.GPUModelRunner.add_requests = _ee_add_requests

    # 3) Hook GPUModelRunner.prepare_inputs to remember current step's input_batch + optional L15 tap
    _orig_prepare_inputs = _mr.GPUModelRunner.prepare_inputs

    def _ee_prepare_inputs(self_mr, *args, **kwargs):
        ib = _orig_prepare_inputs(self_mr, *args, **kwargs)
        _EE_STATE["last_input_batch"] = ib
        # Install Layer-15 hidden-state tap once if telemetry logging is enabled
        if _EE_STATE["log_path"] and _EE_STATE["l15_buf"] is None:
            model = getattr(self_mr, "model", None)
            lm = getattr(model, "language_model", model)
            inner = getattr(lm, "model", lm)
            layers = getattr(inner, "layers", None)
            if layers is not None and len(layers) > 15:
                hc15 = getattr(layers[15], "attn_hyper_connection", None)
                if hc15 is not None and not getattr(hc15, "_lex4_l15_tap", False):
                    buf = torch.zeros((64, 2048), dtype=torch.bfloat16, device=ib.input_ids.device)
                    _EE_STATE["l15_buf"] = buf
                    orig_cam = hc15.combine_and_mix
                    orig_mix = hc15.mix

                    def _wrap_l15(fn):
                        def _wrapped(*a, **kw):
                            hs, block_in, inj = fn(*a, **kw)
                            if block_in.ndim == 2 and block_in.shape[0] <= 64 and block_in.shape[1] == 2048:
                                buf[: block_in.shape[0]].copy_(block_in)
                            return hs, block_in, inj
                        return _wrapped

                    hc15.combine_and_mix = _wrap_l15(orig_cam)
                    hc15.mix = _wrap_l15(orig_mix)
                    hc15._lex4_l15_tap = True
                    print("[lexicon_v4] Layer-15 telemetry tap armed on layers[15].attn_hyper_connection", flush=True)
        return ib

    _mr.GPUModelRunner.prepare_inputs = _ee_prepare_inputs

    # 4) Hook ModelCudaGraphManager.run_fullgraph to populate ws.alive_mask_buf right before graph replay
    _orig_run_fg = _cgu.ModelCudaGraphManager.run_fullgraph

    def _ee_run_fullgraph(self_mgr, desc):
        ws = _get_workspace(plugin_state)
        ib = _EE_STATE["last_input_batch"]
        _EE_STATE["active_logits_n"] = 0
        q = int(desc.uniform_token_count) if desc.uniform_token_count is not None else 1
        if (
            ws is not None
            and tau > 0.0
            and _EE_STATE["req_cum_p"] is not None
            and desc.cg_mode == CUDAGraphMode.FULL
            and q >= 2
            and desc.num_tokens <= max_t
            and desc.num_tokens <= 64
            and ib is not None
            and ib.num_reqs > 0
            and ib.num_tokens == ib.num_reqs * q
            and ib.num_draft_tokens == ib.num_reqs * (q - 1)
        ):
            B = int(ib.num_reqs)
            d = q - 1
            idx = ib.idx_mapping[:B]
            valid = _EE_STATE["req_valid"][idx].unsqueeze(1)  # [B, 1]
            metric = (
                _EE_STATE["req_p"][idx, :d]
                if mode == "step"
                else _EE_STATE["req_cum_p"][idx, :d]
            )
            surv = (~valid) | (metric >= tau)
            if mode == "step":
                surv = torch.cumprod(surv.to(torch.int32), dim=-1).bool()
            if min_drafts > 0:
                surv[:, : min(min_drafts, d)] = True

            # Zero padded requests & dead suffix rows; keep all anchors & surviving drafts alive!
            am = ws.alive_mask_buf
            am[:64].zero_()
            am[0 : desc.num_tokens : q] = 1
            am[: B * q].view(B, q)[:, 1:] = surv.to(torch.uint8)
            _EE_STATE["active_logits_n"] = B * q
        elif ws is not None and tau > 0.0:
            ws.alive_mask_buf[:64].fill_(1)
        return _orig_run_fg(self_mgr, desc)

    _cgu.ModelCudaGraphManager.run_fullgraph = _ee_run_fullgraph

    # 5) Hook rejection_sampler.gather_draft_sampled to mask dead suffix rows -> -1 (100% lossless!)
    if tau > 0.0:
        _orig_gather = _rs.gather_draft_sampled

        def _ee_gather_draft_sampled(
            input_ids,
            positions,
            logits_indices,
            expanded_idx_mapping,
            expanded_local_pos,
            prefill_len,
        ):
            draft_sampled, pos = _orig_gather(
                input_ids,
                positions,
                logits_indices,
                expanded_idx_mapping,
                expanded_local_pos,
                prefill_len,
            )
            n_act = _EE_STATE["active_logits_n"]
            if n_act > 0 and draft_sampled.shape[0] == n_act:
                ws = _get_workspace(plugin_state)
                if ws is not None:
                    alive = ws.alive_mask_buf[logits_indices]
                    draft_sampled = torch.where(alive == 0, -1, draft_sampled)
                _EE_STATE["active_logits_n"] = 0
            return draft_sampled, pos

        _rs.gather_draft_sampled = _ee_gather_draft_sampled

    # 6) Optional telemetry logger on RejectionSampler.__call__ (ONLY when LEX4_EARLY_EXIT_LOG is set!)
    if log_path:
        _orig_rs_call = _rs.RejectionSampler.__call__

        def _ee_logged_rs_call(self_rs, logits, input_batch, draft_logits=None):
            out = _orig_rs_call(self_rs, logits, input_batch, draft_logits)
            if (
                _EE_STATE["req_valid"] is not None
                and input_batch.num_reqs > 0
                and input_batch.num_draft_tokens > 0
                and int(input_batch.num_tokens) <= 64
                and len(_EE_STATE["log_records"]) < 4000
            ):
                B = int(input_batch.num_reqs)
                T = int(input_batch.num_tokens)
                if T % B == 0 and 2 <= (T // B) <= 8:
                    q = T // B
                    d = q - 1
                    idx = input_batch.idx_mapping[:B]
                    val = _EE_STATE["req_valid"][idx].detach().cpu().tolist()
                    n_acc = (out.num_sampled[:B] - 1).detach().cpu().tolist()
                    p_cpu = _EE_STATE["req_p"][idx, :d].detach().cpu().half()
                    cp_cpu = _EE_STATE["req_cum_p"][idx, :d].detach().cpu().half()
                    sc_cpu = _EE_STATE["req_scores"][idx, :d].detach().cpu().half()
                    ids_cpu = input_batch.input_ids[: B * q].view(B, q).detach().cpu()
                    l15 = _EE_STATE["l15_buf"]
                    h15_cpu = (
                        l15[: B * q].view(B, q, 2048).detach().cpu()
                        if (l15 is not None and B * q <= l15.shape[0])
                        else None
                    )
                    for b in range(B):
                        if not val[b]:
                            continue
                        rec = {
                            "q": q,
                            "accepted": int(n_acc[b]),
                            "p": p_cpu[b],
                            "cum_p": cp_cpu[b],
                            "scores": sc_cpu[b],
                            "ids": ids_cpu[b],
                        }
                        if h15_cpu is not None:
                            rec["h15"] = h15_cpu[b]
                        _EE_STATE["log_records"].append(rec)
                    _EE_STATE["log_steps"] += 1
                    if _EE_STATE["log_steps"] % 64 == 0:
                        _flush_log(force=True)
            return out

        _rs.RejectionSampler.__call__ = _ee_logged_rs_call

        _orig_fin = _mr.GPUModelRunner.finish_requests

        def _ee_fin(self_mr, scheduler_output, *args, **kwargs):
            res = _orig_fin(self_mr, scheduler_output, *args, **kwargs)
            _flush_log(force=True)
            return res

        _mr.GPUModelRunner.finish_requests = _ee_fin

    _EE_STATE["hooked"] = True
    print(
        f"[lexicon_v4] lossless early-exit armed (tau={tau}, mode={mode}, min_drafts={min_drafts}, "
        f"max_t={max_t}, log={'ON:' + log_path if log_path else 'OFF'})",
        flush=True,
    )
