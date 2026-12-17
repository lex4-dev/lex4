"""Lightweight unit tests for Lex4 Waves v52 (F1), v53 (F2), and v54 (F3/E).

CPU-only (safe to run alongside a live server or in CI without GPU contention).
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def test_f1_bellman_and_tau_chooser():
    from lex4.engine import early_exit as ee

    cg = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 18, 20, 24, 27, 32, 36, 40]
    ee._EE_STATE["f1_rule"] = "bellman"
    ee._EE_STATE["f1_min_drafts"] = 0
    ee._EE_STATE["f1_tdraft_ms"] = 5.0
    ee._EE_STATE["f1_tbase_ms"] = 25.0
    ee._EE_STATE["f1_crow_ms"] = 7.2

    # High-confidence streak -> full width d_max=7
    cp_hi = np.array([[0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65]], dtype=np.float32)
    assert ee._f1_choose_k_batch(cp_hi, B=1, d_max=7, cg_sizes=cg) == 7

    # Extreme entropy pivot -> shrinks all the way to k=0 (T=1)
    cp_lo = np.array([[0.05, 0.01, 0.002, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    assert ee._f1_choose_k_batch(cp_lo, B=1, d_max=7, cg_sizes=cg) == 0

    # With min_drafts=1, never shrinks below 1
    ee._EE_STATE["f1_min_drafts"] = 1
    assert ee._f1_choose_k_batch(cp_lo, B=1, d_max=7, cg_sizes=cg) == 1

    # BS=2 mixed batch: one confident + one uncertain picks intermediate k
    ee._EE_STATE["f1_min_drafts"] = 0
    cp_mix = np.array(
        [
            [0.92, 0.82, 0.70, 0.55, 0.40, 0.25, 0.15],
            [0.35, 0.10, 0.02, 0.00, 0.00, 0.00, 0.00],
        ],
        dtype=np.float32,
    )
    k_mix = ee._f1_choose_k_batch(cp_mix, B=2, d_max=7, cg_sizes=cg)
    assert 1 <= k_mix <= 5

    # Tau rule respects threshold and free-fill snapping
    ee._EE_STATE["f1_rule"] = "tau"
    ee._EE_STATE["f1_tau"] = 0.25
    cp_t = np.array([[0.80, 0.40, 0.10, 0.02, 0.00]], dtype=np.float32)
    assert ee._f1_choose_k_batch(cp_t, B=1, d_max=5, cg_sizes=cg) == 2


def test_fp8_ue8m0_32x32_roundtrip():
    import train_dspark_v53 as t53

    torch.manual_seed(0)
    w = torch.randn((64, 128), dtype=torch.bfloat16) * 0.25
    q1, s1 = t53.quant_fp8_ue8m0_32x32(w)
    dq1 = t53.dequant_fp8_ue8m0_32x32(q1, s1)
    # Second roundtrip MUST be 100% bit-exact!
    q2, s2 = t53.quant_fp8_ue8m0_32x32(dq1)
    assert torch.equal(q1.view(torch.uint8), q2.view(torch.uint8))
    assert torch.equal(s1.view(torch.uint8), s2.view(torch.uint8))
    rel_err = (dq1.float() - w.float()).norm() / w.float().norm()
    assert rel_err.item() < 0.06


def test_rope_interleaved_forward_inverse_exact():
    import train_dspark_v53 as t53

    dev = torch.device("cpu")
    cos_c, sin_c = t53.build_rope_cos_sin(256, 64, 10000.0, dev)
    x = torch.randn((4, 8, 512), dtype=torch.float32)
    pos = torch.tensor([0, 17, 127, 255], dtype=torch.int64)
    xr = t53.apply_rope_interleaved(x, pos, cos_c, sin_c, nope_dim=448, inverse=False)
    # NoPE channels untouched
    assert torch.equal(x[..., :448], xr[..., :448])
    # Inverse RoPE recovers original vector
    xi = t53.apply_rope_interleaved(xr, pos, cos_c, sin_c, nope_dim=448, inverse=True)
    assert (xi - x).abs().max().item() < 1e-5


def test_mhc_sinkhorn_doubly_stochastic():
    import train_dspark_v53 as t53

    torch.manual_seed(1)
    res = torch.randn((6, 4, 64), dtype=torch.bfloat16)
    fn = torch.randn((24, 256), dtype=torch.float32) * 0.02
    sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
    base = torch.zeros(24, dtype=torch.float32)
    post_mix, comb, layer_in, pre = t53.mhc_pre_delayed(res, fn, sc, base, pre_mix=None)
    assert post_mix.shape == (6, 4, 1)
    assert comb.shape == (6, 4, 4)
    assert layer_in.shape == (6, 64)
    assert pre.shape == (6, 4)
    # Sinkhorn rows & cols sum close to 1.0
    assert (comb.sum(dim=-1) - 1.0).abs().max().item() < 1e-3
    assert (comb.sum(dim=-2) - 1.0).abs().max().item() < 1e-3


def test_v54_wave_skew_safe_allocation_bpw():
    import encode_dsv41_v54 as e54

    E = 384
    sc_bpw = 0.0044
    bpws = []
    for L in range(40):
        counts = np.arange(E, dtype=np.int64)
        t1, t2 = e54.build_wave_skew_safe_tiers(L, E, counts, None, hot_k=128, fisher_alpha=1.0)
        assert t1 == t2
        if L in e54.CHOKE_LAYERS_300:
            assert set(t1) == {2}
        elif L in e54.REUSE_SPLIT_LAYERS:
            assert t1.count(1) == 128 and t1.count(0) == 256
        else:
            assert set(t1) == {1}
        bpws.append(sum(2.0 + 0.5 * t for t in t1) / E + sc_bpw)
    avg_bpw = sum(bpws) / 40.0
    assert abs(avg_bpw - 2.5544) < 1e-4


def test_encoder_stage2_dspark_signature():
    from lex4.engine.encoder import run_stage2_encode

    sig = inspect.signature(run_stage2_encode)
    assert "dspark" in sig.parameters
    assert sig.parameters["dspark"].default is False
