"""100% Mathematically Lossless Zero-Sync Speculative MoE Early-Exit (`alive_mask`) & Telemetry.

Supports BOTH:
  - **DeepSeek-V4.1 `DSparkSpeculator`** (`confidence_head` + `FusedMarkovSampler`, `PIECEWISE` & `FULL`)
  - **Qwen4 `DFlash2Speculator`** (`candidate_sampler.scores`, `FULL` & `PIECEWISE`)

Bypasses attention-backend uniform-query-length and `PIECEWISE` constraints by leaving the captured
CUDA graph geometry untouched while zeroing `ws.alive_mask_buf[r]` for doomed speculative suffix
rows right before graph replay:
  1. Every surviving row `0 .. r2 - 1` runs 100% EXACT `top_k` across ALL MoE layers ->
     **0.000000 KL divergence**, bit-identical target logits.
  2. Every doomed suffix row `r2 .. qlen - 1` skips ALL routed MoE weight loads across ALL layers
     inside `v46_pack_decode_groups_freeride(..., keep_k=0, alive_mask=ws.alive_mask_buf)`, skips
     router miss recording inside `v43_fused_route_resident`, and skips NVMe DiskEngram lookups.
  3. Right before `RejectionSampler._verify_in_chunks`, dead suffix rows are masked to `-1` in
     `draft_sampled` on GPU (zero CPU sync), causing vLLM's native rejection sampler (both greedy
     `T=0` and probabilistic/block-verification `T>0`) to stop cleanly at `r2 - 1` and sample the
     exact pure target bonus token from 100%-exact `target_logits[r2 - 1]`.

Controls (all opt-in, zero overhead when disabled):
  - `LEX4_EARLY_EXIT_TAU`        : Cumulative (or per-step) survival threshold in `(0, 1)`.
                                   Default `0.0` (disabled).
  - `LEX4_EARLY_EXIT_MODE`       : `cum` (default, `cumprod(p) >= tau`) or `step` (first `p < tau`).
  - `LEX4_EARLY_EXIT_MIN_DRAFTS` : Minimum draft tokens always kept alive per request (default `0`).
  - `LEX4_EARLY_EXIT_MAX_T`      : Max decode tokens eligible for early-exit (default `32`).
  - `LEX4_EARLY_EXIT_LOG`        : Optional `.pt` output path to record live `(p, cum_p, accepted,
                                   q, ids, temp)` for offline AUROC / `tau` calibration.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_EE_STATE: dict[str, Any] = {
    "hooked": False,
    "tau": 0.0,
    "mode": "cum",
    "min_drafts": 0,
    "max_t": 40,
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
    # F1 Pre-Target Elastic PIECEWISE Width state (100% lossless, UNIFORM_BATCH-safe)
    "f1_on": False,
    "f1_rule": "bellman",
    "f1_tau": 0.25,
    "f1_min_drafts": 0,
    "f1_sync_mode": "fresh",
    "f1_tdraft_ms": 5.0,
    "f1_tbase_ms": 25.0,
    "f1_crow_ms": 7.2,
    "f1_log_every": 0,
    "f1_copy_stream": None,
    "f1_cum_p_cpu": [None, None],
    "f1_valid_cpu": [None, None],
    "f1_events": [None, None],
    "f1_write_idx": 0,
    "f1_ready_idx": 1,
    "f1_pending": False,
    "f1_has_ready": False,
    "f1_reset_slots": set(),
    "f1_stale_reset_slots": set(),
    "f1_cg_sizes": None,
    "f1_hist": {},
    "f1_steps": 0,
    "f1_sync_ms": 0.0,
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
    if st["f1_on"]:
        st["f1_copy_stream"] = torch.cuda.Stream(device=device)
        st["f1_cum_p_cpu"] = [
            torch.ones((mr, ns), dtype=torch.float32, device="cpu", pin_memory=True),
            torch.ones((mr, ns), dtype=torch.float32, device="cpu", pin_memory=True),
        ]
        st["f1_valid_cpu"] = [
            torch.zeros((mr,), dtype=torch.bool, device="cpu", pin_memory=True),
            torch.zeros((mr,), dtype=torch.bool, device="cpu", pin_memory=True),
        ]
        st["f1_events"] = [torch.cuda.Event(), torch.cuda.Event()]
        st["f1_write_idx"] = 0
        st["f1_ready_idx"] = 1
        st["f1_pending"] = False
        st["f1_has_ready"] = False
    if st["log_path"]:
        st["req_scores"] = torch.zeros((mr, ns, 16), dtype=torch.float32, device=device)


def _f1_snap_cg(t: int, cg_sizes: list[int]) -> int:
    for s in cg_sizes:
        if s >= t:
            return s
    return t


def _f1_choose_k_batch(
    cum_p: np.ndarray,
    B: int,
    d_max: int,
    cg_sizes: list[int],
) -> int:
    """Choose optimal uniform draft width `k_batch in [min_drafts .. d_max]` on GB10."""
    st = _EE_STATE
    min_d = max(0, min(int(st["f1_min_drafts"]), d_max))
    rule = st["f1_rule"]
    if rule == "tau":
        f1_tau = float(st["f1_tau"])
        k_req_max = min_d
        for r in range(B):
            kr = 0
            for j in range(d_max):
                if float(cum_p[r, j]) >= f1_tau:
                    kr = j + 1
                else:
                    break
            if kr > k_req_max:
                k_req_max = kr
        # Free fill: if k+1 snaps to the exact same captured PIECEWISE size, take it for free!
        base_snap = _f1_snap_cg(B * (1 + k_req_max), cg_sizes)
        while k_req_max < d_max and _f1_snap_cg(B * (1 + k_req_max + 1), cg_sizes) == base_snap:
            k_req_max += 1
        return k_req_max

    # Default: Bellman marginal-utility optimizer against calibrated GB10 step latency + PIECEWISE buckets
    t_fixed = float(st["f1_tdraft_ms"]) + float(st["f1_tbase_ms"])
    c_row = float(st["f1_crow_ms"])
    # Precompute cumulative sum of expected accepted tokens for k=0..d_max
    # cum_p is [B, d_max] monotonic survival probability S_{r, j} = P(accept >= j+1)
    col_sum = np.clip(cum_p[:, :d_max], 0.0, 1.0).sum(axis=0)  # [d_max]
    best_k = min_d
    best_rate = -1.0
    acc_sum = float(col_sum[:min_d].sum()) if min_d > 0 else 0.0
    for k in range(min_d, d_max + 1):
        if k > min_d:
            acc_sum += float(col_sum[k - 1])
        exp_toks = float(B) + acc_sum
        t_snap = _f1_snap_cg(B * (1 + k), cg_sizes)
        cost_ms = t_fixed + c_row * float(t_snap)
        rate = exp_toks / max(cost_ms, 1e-3)
        if rate > best_rate:
            best_rate = rate
            best_k = k
    return best_k


def _f1_sync_and_get_slot() -> int | None:
    st = _EE_STATE
    if not st["f1_on"] or st["f1_cum_p_cpu"][0] is None:
        return None
    if st["f1_sync_mode"] == "stale":
        if not st["f1_has_ready"]:
            return None
        return int(st["f1_ready_idx"])
    # Fresh mode: sync on step-t propose's pinned 128-byte D2H copy event (~15 us transfer)
    if not st["f1_pending"]:
        return None
    w = int(st["f1_write_idx"])
    ev = st["f1_events"][w]
    if ev is not None:
        t0 = time.perf_counter()
        ev.synchronize()
        st["f1_sync_ms"] += (time.perf_counter() - t0) * 1000.0
    st["f1_pending"] = False
    return w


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


def _update_alive_mask(
    ws,
    ib,
    *,
    tau: float,
    mode: str,
    min_drafts: int,
    max_t: int,
    num_tokens_padded: int,
    q_override: int | None = None,
) -> None:
    """Populate fixed-address `ws.alive_mask_buf[:64]` on GPU (zero CPU sync)."""
    _EE_STATE["active_logits_n"] = 0
    if ws is None or tau <= 0.0:
        return
    am = ws.alive_mask_buf
    if (
        ib is None
        or _EE_STATE["req_cum_p"] is None
        or int(ib.num_reqs) <= 0
        or int(ib.num_draft_tokens) <= 0
        or num_tokens_padded > 64
    ):
        # v50.2 Fix 1C: on PIECEWISE padded short prefill (e.g., T=30 padded to 32),
        # mask dummy trailing rows [T..63] to 0 so MoE & DiskEngram skip wasted padding!
        if ib is not None and num_tokens_padded <= 64:
            t_real = int(getattr(ib, "num_tokens", 0) or 0)
            if 0 < t_real < num_tokens_padded:
                am[:t_real].fill_(1)
                am[t_real:64].zero_()
                return
        am[:64].fill_(1)
        return

    B = int(ib.num_reqs)
    T = int(ib.num_tokens)
    D = int(ib.num_draft_tokens)
    if T > max_t or T > 64 or (T % B) != 0:
        am[:64].fill_(1)
        return
    q = int(q_override) if q_override is not None else (T // B)
    if q < 2 or T != B * q or D != B * (q - 1):
        am[:64].fill_(1)
        return
    d = q - 1
    if d > _EE_STATE["num_steps"]:
        am[:64].fill_(1)
        return

    idx = ib.idx_mapping[:B]
    valid = _EE_STATE["req_valid"][idx].unsqueeze(1)  # [B, 1]
    metric = (
        _EE_STATE["req_p"][idx, :d]
        if mode == "step"
        else _EE_STATE["req_cum_p"][idx, :d]
    )
    if _EE_STATE.get("marginal_on", False) and B >= 2:
        # v50.2 GPU-only zero-sync B-aware marginal-utility optimizer (mirrors adaptive_verification):
        # Maximizes (B + sum_{kept} cum_p) / (T_base[B] + m * c_row[B]) across all B*d slots (~5 us GPU!).
        t_base = float(_EE_STATE["tbase_b2"]) if B == 2 else float(_EE_STATE["tbase_b2"]) * (0.65 + 0.35 * B)
        c_row = float(_EE_STATE["crow_b2"])
        n_s = B * d
        # Invalid/warmup requests get sentinel 2.0 so they always sort ahead and survive.
        eff = torch.where(valid, metric, torch.full_like(metric, 2.0)).reshape(n_s)
        s_vals, order = torch.sort(eff, descending=True)
        z0 = torch.zeros((1,), dtype=s_vals.dtype, device=s_vals.device)
        csum = torch.cat([z0, torch.cumsum(s_vals.clamp(max=1.0), dim=0)])
        m_grid = torch.arange(n_s + 1, dtype=s_vals.dtype, device=s_vals.device)
        rates = (float(B) + csum) / (t_base + m_grid * c_row)
        m_star = torch.argmax(rates)
        rank = torch.empty((n_s,), dtype=torch.int64, device=s_vals.device)
        rank[order] = torch.arange(n_s, dtype=torch.int64, device=s_vals.device)
        surv = (~valid) | (rank < m_star).view(B, d)
    else:
        surv = (~valid) | (metric >= tau)
    # Enforce monotone prefix invariant so killed slots are strictly a contiguous suffix.
    surv = torch.cumprod(surv.to(torch.int32), dim=-1).bool()
    if min_drafts > 0:
        surv[:, : min(min_drafts, d)] = True

    # Zero padded trailing rows & dead suffix rows; keep every real anchor & surviving draft alive!
    am[:64].zero_()
    am[0 : B * q : q] = 1
    am[: B * q].view(B, q)[:, 1:] = surv.to(torch.uint8)
    _EE_STATE["active_logits_n"] = B * q


def install_hooks(plugin_state: dict[str, Any]) -> None:
    """Install lossless DSpark + DFlash2 early-exit survival pruning, F1 elastic PIECEWISE width, and/or telemetry hooks."""
    tau = float(os.environ.get("LEX4_EARLY_EXIT_TAU", "0") or "0")
    f1_on = (os.environ.get("LEX4_F1_ELASTIC", "0") or "0") == "1"
    log_path = (os.environ.get("LEX4_EARLY_EXIT_LOG") or "").strip()
    if tau <= 0.0 and not f1_on and not log_path:
        return
    if _EE_STATE["hooked"]:
        return

    mode = (os.environ.get("LEX4_EARLY_EXIT_MODE", "cum") or "cum").strip().lower()
    min_drafts = max(0, int(os.environ.get("LEX4_EARLY_EXIT_MIN_DRAFTS", "0") or "0"))
    max_t = int(os.environ.get("LEX4_EARLY_EXIT_MAX_T", "40") or "40")
    _EE_STATE["tau"] = tau
    _EE_STATE["mode"] = mode
    _EE_STATE["min_drafts"] = min_drafts
    _EE_STATE["max_t"] = max_t
    _EE_STATE["log_path"] = log_path
    _EE_STATE["marginal_on"] = os.environ.get("LEX4_EARLY_EXIT_MARGINAL", "0") == "1"
    _EE_STATE["tbase_b2"] = float(os.environ.get("LEX4_EE_TBASE_B2", "85.0") or "85.0")
    _EE_STATE["crow_b2"] = float(os.environ.get("LEX4_EE_CROW_B2", "8.7") or "8.7")
    _EE_STATE["f1_on"] = f1_on
    _EE_STATE["f1_rule"] = (os.environ.get("LEX4_F1_RULE", "bellman") or "bellman").strip().lower()
    _EE_STATE["f1_tau"] = float(os.environ.get("LEX4_F1_TAU", "0.25") or "0.25")
    _EE_STATE["f1_min_drafts"] = max(0, int(os.environ.get("LEX4_F1_MIN_DRAFTS", "0") or "0"))
    _EE_STATE["f1_sync_mode"] = (os.environ.get("LEX4_F1_SYNC_MODE", "fresh") or "fresh").strip().lower()
    _EE_STATE["f1_tdraft_ms"] = float(os.environ.get("LEX4_F1_TDRAFT_MS", "5.0") or "5.0")
    _EE_STATE["f1_tbase_ms"] = float(os.environ.get("LEX4_F1_TBASE_MS", "25.0") or "25.0")
    _EE_STATE["f1_crow_ms"] = float(os.environ.get("LEX4_F1_CROW_MS", "7.2") or "7.2")
    _EE_STATE["f1_log_every"] = max(0, int(os.environ.get("LEX4_F1_LOG_EVERY", "0") or "0"))

    try:
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu import cudagraph_utils as _cgu
        from vllm.v1.worker.gpu import model_runner as _mr
        from vllm.v1.worker.gpu.spec_decode import rejection_sampler as _rs
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: early_exit hooks skipped: {exc}", flush=True)
        return

    hooked_speculators: list[str] = []

    # 1a) Hook DFlash2Speculator.propose (Qwen4) if present
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as _df2

        _orig_df2_propose = _df2.DFlash2Speculator.propose

        def _ee_df2_propose(self_spec, input_batch, *args, **kwargs):
            res = _orig_df2_propose(self_spec, input_batch, *args, **kwargs)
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

        _df2.DFlash2Speculator.propose = _ee_df2_propose
        hooked_speculators.append("DFlash2")
    except Exception:
        pass

    # 1b) Hook DSparkSpeculator (DeepSeek-V4.1) + FusedMarkovSampler confidence_head
    try:
        from vllm.v1.worker.gpu.spec_decode.dspark import speculator as _dsp

        _orig_dsp_load = _dsp.DSparkSpeculator.load_draft_model

        def _ee_dsp_load_draft_model(self_spec, target_model, target_attn_layer_names):
            model = _orig_dsp_load(self_spec, target_model, target_attn_layer_names)
            has_ch = getattr(getattr(model, "model", None), "confidence_head", None) is not None
            if has_ch and not self_spec.use_confidence_head:
                self_spec.use_confidence_head = True
                self_spec.use_acceptance_estimator = False
                print(
                    "[lexicon_v4] DSpark confidence_head enabled for lossless PIECEWISE early-exit",
                    flush=True,
                )
            return model

        _dsp.DSparkSpeculator.load_draft_model = _ee_dsp_load_draft_model

        # Also run confidence_head inside FusedMarkovSampler (captured inside DSpark's FULL CUDA graph!)
        try:
            from vllm.models.deepseek_v41.nvidia.ops import fused_markov as _fm

            if not getattr(_fm.FusedMarkovSampler, "_lex4_ee_conf", False):
                _orig_fm_call = _fm.FusedMarkovSampler.__call__

                def _ee_fm_call(self_fm, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
                    ok = _orig_fm_call(self_fm, spec, num_reqs, head_hidden)
                    if (
                        ok
                        and getattr(spec, "use_confidence_head", False)
                        and getattr(getattr(spec.model, "model", None), "confidence_head", None) is not None
                    ):
                        n_spec = int(spec.num_speculative_steps)
                        anchor_ids = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
                        if n_spec > 1:
                            prev_ids = torch.cat(
                                [anchor_ids.unsqueeze(1), spec.draft_tokens[:num_reqs, : n_spec - 1]],
                                dim=1,
                            )
                        else:
                            prev_ids = anchor_ids.unsqueeze(1)
                        prev_ids = prev_ids.clamp(0, int(spec.vocab_size) - 1)
                        markov_embeds = spec.model.markov_embed(prev_ids.reshape(-1))
                        sample_hidden = head_hidden[spec.sample_indices[: num_reqs * n_spec]]
                        conf = spec.model.compute_confidence(sample_hidden, markov_embeds)
                        spec.draft_token_confidence_probs[:num_reqs].copy_(conf.view(num_reqs, n_spec))
                    return ok

                _fm.FusedMarkovSampler.__call__ = _ee_fm_call
                _fm.FusedMarkovSampler._lex4_ee_conf = True
        except Exception as exc:
            print(f"[lexicon_v4] WARNING: FusedMarkovSampler confidence hook skipped: {exc}", flush=True)

        _orig_dsp_propose = _dsp.DSparkSpeculator.propose

        def _ee_dsp_propose(self_spec, input_batch, *args, **kwargs):
            # Reset target early-exit mask BEFORE DSpark runs! DSpark shares DeepseekV4FlashInferMLASparseImpl
            # (swa_only=True); without this reset, SWA_ALIVE_SKIP blinds DSpark's draft positions 2..5!
            if (tau > 0.0 or f1_on) and not torch.cuda.is_current_stream_capturing():
                ws_pre = _get_workspace(plugin_state)
                if ws_pre is not None:
                    ws_pre.alive_mask_buf[:64].fill_(1)
            res = _orig_dsp_propose(self_spec, input_batch, *args, **kwargs)
            dummy_run = bool(kwargs.get("dummy_run", False))
            is_profile = bool(kwargs.get("is_profile", False))
            if dummy_run or is_profile or torch.cuda.is_current_stream_capturing():
                return res
            if not getattr(self_spec, "use_confidence_head", False):
                return res
            num_reqs = int(getattr(input_batch, "num_reqs", 0))
            if num_reqs <= 0:
                if f1_on:
                    _EE_STATE["f1_pending"] = False
                return res
            conf_buf = getattr(self_spec, "draft_token_confidence_probs", None)
            if conf_buf is None:
                return res
            num_spec = kwargs.get("num_speculative_tokens")
            n_steps = int(self_spec.num_speculative_steps)
            _ensure_tables(int(self_spec.max_num_reqs), n_steps, conf_buf.device)
            idx = input_batch.idx_mapping[:num_reqs]
            if num_spec is not None and int(num_spec) == 0:
                _EE_STATE["req_p"][idx, :n_steps] = 1.0
                _EE_STATE["req_cum_p"][idx, :n_steps] = 1.0
                _EE_STATE["req_valid"][idx] = False
                if f1_on:
                    _EE_STATE["f1_pending"] = False
                    _EE_STATE["f1_has_ready"] = False
                return res
            probs = conf_buf[:num_reqs, :n_steps].clamp(0.0, 1.0)
            _EE_STATE["req_p"][idx, :n_steps] = probs
            _EE_STATE["req_cum_p"][idx, :n_steps] = torch.cumprod(probs, dim=-1)
            _EE_STATE["req_valid"][idx] = True
            if f1_on and _EE_STATE["f1_copy_stream"] is not None:
                cs = _EE_STATE["f1_copy_stream"]
                cur_s = torch.cuda.current_stream(conf_buf.device)
                if _EE_STATE["f1_sync_mode"] == "stale":
                    # Previous write slot becomes ready (sync its already-landed event), flip write slot
                    if _EE_STATE["f1_pending"]:
                        prev_w = int(_EE_STATE["f1_write_idx"])
                        ev_prev = _EE_STATE["f1_events"][prev_w]
                        if ev_prev is not None:
                            ev_prev.synchronize()
                        _EE_STATE["f1_ready_idx"] = prev_w
                        _EE_STATE["f1_write_idx"] = prev_w ^ 1
                        _EE_STATE["f1_has_ready"] = True
                w = int(_EE_STATE["f1_write_idx"])
                cs.wait_stream(cur_s)
                with torch.cuda.stream(cs):
                    _EE_STATE["f1_cum_p_cpu"][w].copy_(_EE_STATE["req_cum_p"], non_blocking=True)
                    _EE_STATE["f1_valid_cpu"][w].copy_(_EE_STATE["req_valid"], non_blocking=True)
                    _EE_STATE["f1_events"][w].record(cs)
                _EE_STATE["f1_pending"] = True
                if _EE_STATE["f1_sync_mode"] == "stale":
                    _EE_STATE["f1_stale_reset_slots"] = set(_EE_STATE["f1_reset_slots"])
                else:
                    _EE_STATE["f1_stale_reset_slots"].clear()
                _EE_STATE["f1_reset_slots"].clear()
            return res

        _dsp.DSparkSpeculator.propose = _ee_dsp_propose
        hooked_speculators.append("DSpark")
    except Exception as exc:
        print(f"[lexicon_v4] WARNING: DSpark early_exit hook skipped: {exc}", flush=True)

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
                    if f1_on:
                        _EE_STATE["f1_reset_slots"].update(new_indices)
        return res

    _mr.GPUModelRunner.add_requests = _ee_add_requests

    # 2a) Hook GPUModelRunner.finish_requests to invalidate finished request slots cleanly
    _orig_fin_reqs = _mr.GPUModelRunner.finish_requests

    def _ee_finish_requests(self_mr, scheduler_output, *args, **kwargs):
        if _EE_STATE["req_valid"] is not None:
            r2i = getattr(getattr(self_mr, "req_states", None), "req_id_to_index", None)
            if r2i:
                fin_indices = []
                for req_id in getattr(scheduler_output, "finished_req_ids", ()) or ():
                    ri = r2i.get(req_id)
                    if ri is not None and ri < _EE_STATE["max_reqs"]:
                        fin_indices.append(int(ri))
                if fin_indices:
                    t_idx = torch.tensor(fin_indices, dtype=torch.long, device=_EE_STATE["req_valid"].device)
                    _EE_STATE["req_p"][t_idx] = 1.0
                    _EE_STATE["req_cum_p"][t_idx] = 1.0
                    _EE_STATE["req_valid"][t_idx] = False
                    if f1_on:
                        _EE_STATE["f1_reset_slots"].update(fin_indices)
        res = _orig_fin_reqs(self_mr, scheduler_output, *args, **kwargs)
        if log_path:
            _flush_log(force=True)
        return res

    _mr.GPUModelRunner.finish_requests = _ee_finish_requests

    # 2b) F1 Pre-Target Elastic PIECEWISE Width on GPUModelRunner.gather_batch_req_state
    #     Shrinks uniform decode verification width `1 + k_batch` BEFORE target runs (0.000000 KL,
    #     UNIFORM_BATCH-safe, DiskEngram-safe, IndexerDynWidth-safe, full-vocab block-verify exact!).
    if f1_on and hasattr(_mr.GPUModelRunner, "gather_batch_req_state"):
        _orig_gather_brs = _mr.GPUModelRunner.gather_batch_req_state

        def _f1_gather_batch_req_state(self_mr, scheduler_output, dummy_run=False):
            brs, uniform_tok = _orig_gather_brs(self_mr, scheduler_output, dummy_run)
            if (
                dummy_run
                or brs is None
                or getattr(brs, "has_prefill", True)
                or getattr(brs, "num_draft_tokens_np", None) is None
                or int(getattr(self_mr, "dp_size", 1) or 1) > 1
                or getattr(self_mr, "pcp_manager", None) is not None
                or getattr(self_mr, "adaptive_verification", None) is not None
                or bool(getattr(scheduler_output, "has_structured_output_requests", False))
                or bool(getattr(scheduler_output, "structured_output_request_ids", None))
            ):
                return brs, uniform_tok
            ms = getattr(self_mr, "model_state", None)
            if ms is not None and int(getattr(ms, "num_new_sampled_tokens_per_step", 1) or 1) != 1:
                return brs, uniform_tok
            B = len(brs.req_ids)
            d_arr = brs.num_draft_tokens_np
            if B <= 0 or len(d_arr) != B:
                return brs, uniform_tok
            d_max = int(d_arr[0])
            if d_max <= 0 or not bool((d_arr == d_max).all()):
                return brs, uniform_tok
            if not bool((brs.num_scheduled_tokens == (1 + d_max)).all()):
                return brs, uniform_tok
            slot = _f1_sync_and_get_slot()
            if slot is None:
                return brs, uniform_tok
            idx = brs.idx_mapping_np
            reset_set = _EE_STATE["f1_reset_slots"]
            stale_reset = _EE_STATE["f1_stale_reset_slots"] if _EE_STATE["f1_sync_mode"] == "stale" else ()
            if reset_set or stale_reset:
                for ri in idx:
                    ri_i = int(ri)
                    if ri_i in reset_set or ri_i in stale_reset:
                        return brs, uniform_tok
            v_arr = _EE_STATE["f1_valid_cpu"][slot].numpy()
            if int(idx.max()) >= len(v_arr) or not bool(v_arr[idx].all()):
                return brs, uniform_tok
            cp_full = _EE_STATE["f1_cum_p_cpu"][slot].numpy()
            if d_max > cp_full.shape[1]:
                return brs, uniform_tok
            cum_p = cp_full[idx, :d_max]
            cg_sizes = _EE_STATE["f1_cg_sizes"]
            if cg_sizes is None:
                cgm = getattr(self_mr, "cudagraph_manager", None)
                raw_cs = getattr(cgm, "capture_sizes", None) or getattr(
                    getattr(getattr(self_mr, "vllm_config", None), "compilation_config", None),
                    "cudagraph_capture_sizes",
                    None,
                )
                cg_sizes = sorted(int(x) for x in raw_cs) if raw_cs else [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 18, 20, 24, 32, 40]
                _EE_STATE["f1_cg_sizes"] = cg_sizes
            k_batch = _f1_choose_k_batch(cum_p, B, d_max, cg_sizes)
            _EE_STATE["f1_steps"] += 1
            _EE_STATE["f1_hist"][k_batch] = _EE_STATE["f1_hist"].get(k_batch, 0) + 1
            log_ev = int(_EE_STATE["f1_log_every"])
            if log_ev > 0 and (_EE_STATE["f1_steps"] % log_ev == 0):
                n_s = _EE_STATE["f1_steps"]
                h_str = ",".join(f"{k}:{v}" for k, v in sorted(_EE_STATE["f1_hist"].items()))
                mean_k = sum(k * v for k, v in _EE_STATE["f1_hist"].items()) / max(1, n_s)
                print(
                    f"[lex4_f1_elastic] steps={n_s} mean_k={mean_k:.2f}/{d_max} "
                    f"avg_sync={_EE_STATE['f1_sync_ms']/max(1,n_s):.3f}ms hist={{{h_str}}}",
                    flush=True,
                )
            if k_batch >= d_max:
                return brs, uniform_tok
            q_dyn = 1 + k_batch
            t_dyn = B * q_dyn
            new_brs = brs._replace(
                num_scheduled_tokens=np.full(B, q_dyn, dtype=np.int32),
                num_tokens=t_dyn,
                num_draft_tokens_np=np.full(B, k_batch, dtype=np.int32),
            )
            return new_brs, q_dyn

        _mr.GPUModelRunner.gather_batch_req_state = _f1_gather_batch_req_state

    # 3) Hook GPUModelRunner.prepare_inputs to remember current step's input_batch & safely reset alive_mask
    #    (guarantees eager / exact / prefill steps never inherit a stale mask from the previous decode step!)
    _orig_prepare_inputs = _mr.GPUModelRunner.prepare_inputs

    def _ee_prepare_inputs(self_mr, *args, **kwargs):
        ib = _orig_prepare_inputs(self_mr, *args, **kwargs)
        _EE_STATE["last_input_batch"] = ib
        _EE_STATE["active_logits_n"] = 0
        if tau > 0.0 or f1_on:
            ws = _get_workspace(plugin_state)
            if ws is not None:
                ws.alive_mask_buf[:64].fill_(1)
        # Optional Layer-15 hidden-state tap (Qwen4 telemetry only)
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
        return ib

    _mr.GPUModelRunner.prepare_inputs = _ee_prepare_inputs

    # 4a) Hook ModelCudaGraphManager.run_fullgraph (FULL CUDA graphs)
    _orig_run_fg = _cgu.ModelCudaGraphManager.run_fullgraph

    def _ee_run_fullgraph(self_mgr, desc):
        ws = _get_workspace(plugin_state)
        ib = _EE_STATE["last_input_batch"]
        q = int(desc.uniform_token_count) if desc.uniform_token_count is not None else 1
        active_tg = False
        if desc.cg_mode == CUDAGraphMode.FULL and q >= 2:
            _update_alive_mask(
                ws, ib, tau=tau, mode=mode, min_drafts=min_drafts, max_t=max_t,
                num_tokens_padded=int(desc.num_tokens), q_override=q,
            )
            active_tg = True
        elif ws is not None and tau > 0.0:
            ws.alive_mask_buf[:64].fill_(1)
            _EE_STATE["active_logits_n"] = 0
        _EE_STATE["in_target_graph"] = active_tg
        try:
            return _orig_run_fg(self_mgr, desc)
        finally:
            _EE_STATE["in_target_graph"] = False

    _cgu.ModelCudaGraphManager.run_fullgraph = _ee_run_fullgraph

    # 4b) Hook ModelCudaGraphManager.run_pw_graph (PIECEWISE / Breakable CUDA graphs — DeepSeek-V4.1!)
    if hasattr(_cgu.ModelCudaGraphManager, "run_pw_graph"):
        _orig_run_pw = _cgu.ModelCudaGraphManager.run_pw_graph

        def _ee_run_pw_graph(self_mgr, model, model_inputs):
            active_tg = False
            if (
                (tau > 0.0 or f1_on)
                and getattr(self_mgr, "_graphs_captured", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                ws = _get_workspace(plugin_state)
                ib = _EE_STATE["last_input_batch"]
                t_ref = model_inputs.get("positions")
                if t_ref is None:
                    t_ref = model_inputs.get("input_ids")
                n_pad = int(t_ref.shape[0]) if t_ref is not None else 999999
                if tau > 0.0:
                    _update_alive_mask(
                        ws, ib, tau=tau, mode=mode, min_drafts=min_drafts, max_t=max_t,
                        num_tokens_padded=n_pad, q_override=None,
                    )
                    active_tg = _EE_STATE.get("active_logits_n", 0) > 0
                elif ws is not None and ib is not None:
                    # Pure F1 mode (tau=0): keep all real T_dyn rows alive and zero padded tail [T_dyn:64]
                    t_real = int(getattr(ib, "num_tokens", 0) or 0)
                    if 0 < t_real <= 64 and n_pad <= 64:
                        ws.alive_mask_buf[:t_real].fill_(1)
                        if t_real < 64:
                            ws.alive_mask_buf[t_real:64].zero_()
                        active_tg = True
            _EE_STATE["in_target_graph"] = active_tg
            try:
                return _orig_run_pw(self_mgr, model, model_inputs)
            finally:
                _EE_STATE["in_target_graph"] = False

        _cgu.ModelCudaGraphManager.run_pw_graph = _ee_run_pw_graph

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
                if T % B == 0 and 2 <= (T // B) <= 16:
                    q = T // B
                    d = q - 1
                    idx = input_batch.idx_mapping[:B]
                    val = _EE_STATE["req_valid"][idx].detach().cpu().tolist()
                    n_acc = (out.num_sampled[:B] - 1).detach().cpu().tolist()
                    p_cpu = _EE_STATE["req_p"][idx, :d].detach().cpu().float()
                    cp_cpu = _EE_STATE["req_cum_p"][idx, :d].detach().cpu().float()
                    ids_cpu = input_batch.input_ids[: B * q].view(B, q).detach().cpu()
                    temps_cpu = None
                    try:
                        temps_cpu = self_rs.sampler.sampling_states.temperature.gpu[idx].detach().cpu().tolist()
                    except Exception:
                        pass
                    sc_t = _EE_STATE.get("req_scores")
                    sc_cpu = sc_t[idx, :d].detach().cpu().half() if sc_t is not None else None
                    l15 = _EE_STATE["l15_buf"]
                    h15_cpu = (
                        l15[: B * q].view(B, q, 2048).detach().cpu()
                        if (l15 is not None and B * q <= l15.shape[0])
                        else None
                    )
                    for b in range(B):
                        if not val[b]:
                            continue
                        rec: dict[str, Any] = {
                            "q": q,
                            "accepted": int(n_acc[b]),
                            "p": p_cpu[b],
                            "cum_p": cp_cpu[b],
                            "ids": ids_cpu[b],
                        }
                        if temps_cpu is not None:
                            rec["temp"] = float(temps_cpu[b])
                        if sc_cpu is not None:
                            rec["scores"] = sc_cpu[b]
                        if h15_cpu is not None:
                            rec["h15"] = h15_cpu[b]
                        _EE_STATE["log_records"].append(rec)
                    _EE_STATE["log_steps"] += 1
                    if _EE_STATE["log_steps"] % 32 == 0:
                        _flush_log(force=True)
            return out

        _rs.RejectionSampler.__call__ = _ee_logged_rs_call

    _EE_STATE["hooked"] = True
    f1_desc = (
        f"ON(rule={_EE_STATE['f1_rule']},sync={_EE_STATE['f1_sync_mode']},min_d={_EE_STATE['f1_min_drafts']},"
        f"tau={_EE_STATE['f1_tau']},tbase={_EE_STATE['f1_tbase_ms']},crow={_EE_STATE['f1_crow_ms']})"
        if f1_on
        else "OFF"
    )
    print(
        f"[lexicon_v4] lossless early-exit armed (spec={hooked_speculators}, tau={tau}, mode={mode}, "
        f"min_drafts={min_drafts}, max_t={max_t}, f1_elastic={f1_desc}, log={'ON:' + log_path if log_path else 'OFF'})",
        flush=True,
    )
