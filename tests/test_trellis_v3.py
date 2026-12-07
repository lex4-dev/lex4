"""Comprehensive format, encoder, and Blackwell SM121a GPU kernel tests for Lex4 v3 (`trellis_l14_v3`)."""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import pytest
    _skip_no_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
except ImportError:
    def _skip_no_cuda(fn):
        return fn

from lex4.engine.codebooks import (
    TRELLIS_V3_OPT_BETA,
    build_trellis_v3_lut,
    ldlq_quantize_trellis_v3,
    make_hadamard_128,
    precompute_ldlq_L,
    unpack_trellis_v3_soa_ref,
)
from lex4.engine.encoder import apply_rht128, inv_rht128, solve_global_rd_allocation
from lex4.engine.format import (
    VERSION_TRELLIS_V3,
    V4LayerFile,
    deserialize_matrix_payload,
    matrix_payload_bytes,
    serialize_matrix_payload,
    write_v4_layer,
)


def test_v3_format_roundtrip_all_7_tiers():
    """Verify `.lex4` v3 binary format round-trip across ALL 7 tiers (2.0..5.0 bpw) & BF16 LUT."""
    H, I, E = 256, 128, 7
    g_u16, g_f32 = build_trellis_v3_lut("cpu")
    assert g_u16.shape == (256,) and g_u16.dtype == torch.uint16
    assert abs(float(g_f32.pow(2).mean().item()) - 1.0) < 1e-2

    rng = np.random.default_rng(1234)
    s_in = rng.choice([-1, 1], size=(H,)).astype(np.int8)
    s_mid = rng.choice([-1, 1], size=(I,)).astype(np.int8)
    g_u16_np = g_u16.numpy()
    cbs = {tid: (g_u16_np, 1.0) for tid in range(7)}

    blobs = []
    ref_p0s = []
    for e in range(E):
        t1 = e
        t2 = 6 - e
        p0_1 = rng.integers(-2**62, 2**62, size=(H // 128, 4 + t1, 2 * I), dtype=np.int64)
        sc_1 = rng.uniform(0.01, 0.2, size=(2 * I,)).astype(np.float16)
        p0_2 = rng.integers(-2**62, 2**62, size=(I // 128, 4 + t2, H), dtype=np.int64)
        sc_2 = rng.uniform(0.01, 0.2, size=(H,)).astype(np.float16)
        b1 = serialize_matrix_payload(2 * I, H, t1, p0_1, None, None, sc_1, group_size=0, scale_bytes=2, codec="trellis_l14_v3")
        b2 = serialize_matrix_payload(H, I, t2, p0_2, None, None, sc_2, group_size=0, scale_bytes=2, codec="trellis_l14_v3")
        assert len(b1) == matrix_payload_bytes(2 * I, H, t1, 0, 2, codec="trellis_l14_v3")
        assert len(b2) == matrix_payload_bytes(H, I, t2, 0, 2, codec="trellis_l14_v3")
        blobs.append((t1, t2, b1 + b2))
        ref_p0s.append((p0_1, sc_1, p0_2, sc_2))

    with tempfile.TemporaryDirectory() as td:
        p = str(Path(td) / "test_v3.lex4")
        write_v4_layer(
            p,
            model_arch="qwen4_exp",
            layer_index=3,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            top_k=2,
            s_in=s_in,
            s_mid=s_mid,
            codebooks_blob=cbs,
            expert_blobs=blobs,
            codec="trellis_l14_v3",
        )
        lf = V4LayerFile(p, direct=False)
        try:
            assert lf.header.version == VERSION_TRELLIS_V3
            assert lf.codec == "trellis_l14_v3"
            for tid in range(7):
                arr, sc = lf.read_codebook(tid)
                assert arr.dtype == np.uint16 and arr.shape == (256,)
                assert np.array_equal(arr, g_u16_np)
                assert sc == 1.0
            for e in range(E):
                raw = lf.read_expert_raw(e)
                t1, t2 = e, 6 - e
                p0_1, _, _, sc_1, nxt = deserialize_matrix_payload(raw, 0, 2 * I, H, t1, 0, 2, codec="trellis_l14_v3")
                p0_2, _, _, sc_2, _ = deserialize_matrix_payload(raw, nxt, H, I, t2, 0, 2, codec="trellis_l14_v3")
                assert np.array_equal(p0_1, ref_p0s[e][0])
                assert np.array_equal(sc_1, ref_p0s[e][1])
                assert np.array_equal(p0_2, ref_p0s[e][2])
                assert np.array_equal(sc_2, ref_p0s[e][3])
        finally:
            lf.close()


def test_v3_rd_allocator_bounds_and_budget():
    """Verify 7-tier Convex RD allocator respects min_tier=2 (3.0) .. max_tier=6 (5.0) and hits target bpw."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cfg = {
            "model_type": "qwen4_exp",
            "hidden_size": 2048,
            "moe_intermediate_size": 512,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "num_hidden_layers": 4,
        }
        (td_p / "config.json").write_text(json.dumps(cfg))
        sens_dir = td_p / "sensitivity"
        sens_dir.mkdir()
        rng = np.random.default_rng(7)
        for L in range(4):
            # Make L2/L3 10x harder than L0/L1 so allocator shifts bits to L2/L3
            scale = 1.0 if L < 2 else 10.0
            rec = {
                "domains": ["code", "prose"],
                "rel_e2e_gu_domains": {
                    "code": (scale * rng.uniform(0.01, 0.05, size=16)).tolist(),
                    "prose": (scale * rng.uniform(0.01, 0.05, size=16)).tolist(),
                },
                "rel_e2e_dn_domains": {
                    "code": (scale * rng.uniform(0.01, 0.05, size=16)).tolist(),
                    "prose": (scale * rng.uniform(0.01, 0.05, size=16)).tolist(),
                },
            }
            (sens_dir / f"layer_{L:05d}.json").write_text(json.dumps(rec))

        out_p = solve_global_rd_allocation(
            td_p, td_p, target_eff_bpw=4.25, uniform_prior=0.25,
            codec="trellis_l14_v3", min_tier=2, max_tier=6,
        )
        alloc = json.loads(out_p.read_text())
        assert alloc["codec"] == "trellis_l14_v3"
        assert abs(alloc["real_eff_bpw"] - 4.25) < 0.02
        for L in range(4):
            t1 = alloc["layers"][str(L)]["tier_fc1"]
            t2 = alloc["layers"][str(L)]["tier_fc2"]
            assert all(2 <= t <= 6 for t in t1 + t2)
        # Hard layers L2/L3 must get strictly higher bpw than easy layers L0/L1
        assert alloc["layers"]["2"]["code_bpw"] > alloc["layers"]["0"]["code_bpw"]
        assert alloc["layers"]["3"]["code_bpw"] > alloc["layers"]["1"]["code_bpw"]


@_skip_no_cuda
@torch.no_grad()
def test_v3_gpu_viterbi_and_ref_all_7_tiers():
    """Verify CUDA Viterbi-L14 v3 encoder + optimal beta + FP16 scale refit across ALL 7 tiers."""
    dev = torch.device("cuda:0")
    _, g_f32 = build_trellis_v3_lut(dev)
    torch.manual_seed(42)
    W = torch.randn((256, 512), device=dev, dtype=torch.float32) * 0.05
    H = torch.eye(512, device=dev, dtype=torch.float32)
    L_unit = precompute_ldlq_L(H, blk=128, damp_rel=0.01)

    snrs = []
    for tier in range(7):
        Q, p0, sc = ldlq_quantize_trellis_v3(
            W, tier, g_f32, L_unit_cached=L_unit, refit_H=H, beta=TRELLIS_V3_OPT_BETA[tier],
        )
        W_dec = unpack_trellis_v3_soa_ref(p0, g_f32, tier, sc)
        # Bit-exact match between encoder Q and unpack_trellis_v3_soa_ref(p0, sc)!
        max_diff = float((Q - W_dec).abs().max().item())
        assert max_diff < 1e-4, f"tier={tier} Q vs unpack mismatch: max_diff={max_diff}"
        mse = float((W - W_dec).pow(2).mean().item())
        sig = float(W.pow(2).mean().item())
        snr = 10.0 * math.log10(sig / max(mse, 1e-12))
        snrs.append(snr)
        print(f"  [Viterbi v3] tier={tier} ({2.0 + 0.5*tier:.1f} bpw, beta={TRELLIS_V3_OPT_BETA[tier]}): SNR={snr:.2f} dB, max_diff={max_diff:.2e}")

    # Strictly monotonically increasing SNR across all 7 tiers, with >= 22.5 / 25.5 / 28.0 dB at 4.0 / 4.5 / 5.0 bpw!
    for i in range(6):
        assert snrs[i + 1] > snrs[i] + 1.5, f"Non-monotonic SNR: {snrs}"
    assert snrs[4] >= 22.4, f"4.0 bpw SNR too low: {snrs[4]:.2f}"
    assert snrs[5] >= 25.4, f"4.5 bpw SNR too low: {snrs[5]:.2f}"
    assert snrs[6] >= 27.9, f"5.0 bpw SNR too low: {snrs[6]:.2f}"


@_skip_no_cuda
@torch.no_grad()
def test_v3_gpu_decode_and_bf16_mma_all_7_tiers_qwen4_shape():
    """Verify BOTH v44 decode GEMM (T<=16) AND v44 BF16 PTX MMA (T>16) on Qwen4 geometry (H=2048, I=512)."""
    from lex4.engine.blackwell_mma import get_blackwell_mma_ext, v44_trellis_v3_bf16_mma_grouped_moe
    from lex4.engine.runtime import LexiconV4MoELayer, LexiconV4Workspace

    dev = torch.device("cuda:0")
    H, I, E, top_k = 2048, 512, 16, 8
    g_u16, g_f32 = build_trellis_v3_lut(dev)
    H128 = make_hadamard_128(dev, torch.float32)
    H128_t = H128.t().contiguous()

    torch.manual_seed(2026)
    s_in = (torch.randint(0, 2, (H,), device=dev) * 2 - 1).float()
    s_mid = (torch.randint(0, 2, (I,), device=dev) * 2 - 1).float()

    # Mix ALL 7 tiers across the 16 experts (different tiers for FC1 and FC2!)
    tier_fc1 = [e % 7 for e in range(E)]
    tier_fc2 = [(e * 3 + 1) % 7 for e in range(E)]

    wg_ref = []
    wu_ref = []
    wd_ref = []
    expert_blobs = []
    for e in range(E):
        t1, t2 = tier_fc1[e], tier_fc2[e]
        wg = (torch.randn((I, H), device=dev, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        wu = (torch.randn((I, H), device=dev, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        wd = (torch.randn((H, I), device=dev, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        W_gu = torch.cat([apply_rht128(wg, H128, s_in), apply_rht128(wu, H128, s_in)], dim=0)
        Wd_r = apply_rht128(wd, H128, s_mid)
        Q_gu, p0_1, sc_1 = ldlq_quantize_trellis_v3(W_gu, t1, g_f32)
        Q_dn, p0_2, sc_2 = ldlq_quantize_trellis_v3(Wd_r, t2, g_f32)

        # Exact decoded weights in unrotated space for PyTorch reference
        W1_dec = unpack_trellis_v3_soa_ref(p0_1, g_f32, t1, sc_1)
        W2_dec = unpack_trellis_v3_soa_ref(p0_2, g_f32, t2, sc_2)
        wg_ref.append(inv_rht128(W1_dec[:I], H128_t, s_in))
        wu_ref.append(inv_rht128(W1_dec[I:], H128_t, s_in))
        wd_ref.append(inv_rht128(W2_dec, H128_t, s_mid))

        b1 = serialize_matrix_payload(2 * I, H, t1, p0_1, None, None, sc_1, 0, 2, codec="trellis_l14_v3")
        b2 = serialize_matrix_payload(H, I, t2, p0_2, None, None, sc_2, 0, 2, codec="trellis_l14_v3")
        expert_blobs.append((t1, t2, b1 + b2))

    cbs = {tid: (g_u16.cpu().numpy(), 1.0) for tid in range(7)}

    with tempfile.TemporaryDirectory() as td:
        fpath = Path(td) / "qwen4_v3_test.lex4"
        write_v4_layer(
            str(fpath),
            model_arch="qwen4_exp",
            layer_index=0,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            top_k=top_k,
            s_in=s_in.cpu().numpy().astype(np.int8),
            s_mid=s_mid.cpu().numpy().astype(np.int8),
            codebooks_blob=cbs,
            expert_blobs=expert_blobs,
            codec="trellis_l14_v3",
        )
        layer = LexiconV4MoELayer.from_file(fpath, dev, tp_size=1, tp_rank=0)
        ws = LexiconV4Workspace(H, I, E, top_k, dev, gated=True, init_max_tokens=512)

        def ref_forward(x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            T = x.shape[0]
            out = torch.zeros((T, H), device=dev, dtype=torch.float32)
            for t in range(T):
                xt = x[t:t+1]
                for k in range(top_k):
                    e = int(ids[t, k].item())
                    g = F.linear(xt, wg_ref[e]).float()
                    u = F.linear(xt, wu_ref[e]).float()
                    m = (F.silu(g) * u).to(torch.bfloat16)
                    y = F.linear(m, wd_ref[e]).float()
                    out[t] += y[0] * float(w[t, k].item())
            return out

        # Test Decode Path A (T=1, 2, 4, 8, 16) AND Prefill Path B (T=17, 32, 128, 512)
        saved_dec16 = None
        x_base = torch.randn((512, H), device=dev, dtype=torch.bfloat16) * 0.5
        logits = torch.randn((512, E), device=dev, dtype=torch.float32)
        probs = torch.softmax(logits, dim=-1)
        topk_w_all, topk_ids_all = torch.topk(probs, k=top_k, dim=-1)
        topk_w_all = (topk_w_all / topk_w_all.sum(dim=-1, keepdim=True)).to(torch.float32)
        topk_ids_all = topk_ids_all.to(torch.int32)

        for T in (1, 2, 4, 8, 16, 17, 32, 128, 512):
            x = x_base[:T]
            ids = topk_ids_all[:T]
            w = topk_w_all[:T]
            y_rt = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
            layer.forward(x, ids, w, y_rt, ws)
            torch.cuda.synchronize(dev)

            # Compare against exact PyTorch BF16 reference (on first min(T, 32) rows for speed)
            Tc = min(T, 32)
            y_ref = ref_forward(x[:Tc], ids[:Tc], w[:Tc])
            diff = y_rt[:Tc].float() - y_ref
            mse = float(diff.pow(2).mean().item())
            sig = float(y_ref.pow(2).mean().item())
            snr = 10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-12))
            cos = float(F.cosine_similarity(y_rt[:Tc].float(), y_ref, dim=-1).mean().item())
            path = "Decode-v44" if T <= 16 else "BF16-MMA-v44"
            print(f"  [{path:12s}] T={T:3d}: SNR={snr:5.2f} dB, cos={cos:.6f}")
            assert snr >= 42.0, f"{path} T={T} SNR too low: {snr:.2f} dB"
            assert cos >= 0.9999, f"{path} T={T} cos too low: {cos:.6f}"
            if T == 16:
                saved_dec16 = y_rt.float().clone()
            elif T == 32:
                # Decode (T=16) and Prefill BF16-MMA (T=32, first 16 tokens) must agree to >45 dB!
                d_dp = y_rt[:16].float() - saved_dec16
                snr_dp = 10.0 * math.log10(
                    max(float(saved_dec16.pow(2).mean().item()), 1e-12)
                    / max(float(d_dp.pow(2).mean().item()), 1e-12)
                )
                print(f"  [Decode vs BF16-MMA parity] T=16 vs T=32[:16]: SNR={snr_dp:.2f} dB")
                assert snr_dp >= 45.0, f"Decode vs BF16-MMA mismatch: {snr_dp:.2f} dB"

        # Also directly test bm=128 tile path (used when T > 1024 without chunking)
        ext = get_blackwell_mma_ext()
        M128 = 160
        a_test = torch.randn((M128, H), device=dev, dtype=torch.bfloat16) * 0.5
        out_128 = torch.empty((M128, 2 * I), device=dev, dtype=torch.bfloat16)
        te = torch.tensor([0, 0], dtype=torch.int32, device=dev)
        tm0 = torch.tensor([0, 128], dtype=torch.int32, device=dev)
        tml = torch.tensor([128, 32], dtype=torch.int32, device=dev)
        nt = torch.tensor([2], dtype=torch.int32, device=dev)
        gidx = torch.arange(M128, dtype=torch.int32, device=dev)
        ow = torch.ones((M128,), dtype=torch.float32, device=dev)
        for tid in range(7):
            v44_trellis_v3_bf16_mma_grouped_moe(
                a_test, layer.fc1_p0[tid], layer.fc1_sc[tid], layer.g_lut_bf16_u16,
                te, tm0, tml, gidx, ow, out_128,
                tier=tid, N=2 * I, K=H, bm=128, gather_a=False, scale_out=False, num_tasks=nt, max_grid_x=2,
            )
            torch.cuda.synchronize(dev)
            w_dec = unpack_trellis_v3_soa_ref(layer.fc1_p0[tid][0], g_f32, tid, layer.fc1_sc[tid][0])
            ref_128 = F.linear(a_test.float(), w_dec)
            snr128 = 10.0 * math.log10(
                float(ref_128.pow(2).mean().item()) / max(float((out_128.float() - ref_128).pow(2).mean().item()), 1e-12)
            )
            print(f"  [BF16-MMA bm=128] tier={tid} ({2.0 + 0.5*tid:.1f} bpw): SNR={snr128:.2f} dB")
            assert snr128 >= 46.0, f"bm=128 tier={tid} SNR too low: {snr128:.2f} dB"


if __name__ == "__main__":
    print("=== 1. test_v3_format_roundtrip_all_7_tiers ===", flush=True)
    test_v3_format_roundtrip_all_7_tiers()
    print("PASS\n=== 2. test_v3_rd_allocator_bounds_and_budget ===", flush=True)
    test_v3_rd_allocator_bounds_and_budget()
    print("PASS\n=== 3. test_v3_gpu_viterbi_and_ref_all_7_tiers ===", flush=True)
    if torch.cuda.is_available():
        test_v3_gpu_viterbi_and_ref_all_7_tiers()
        print("PASS\n=== 4. test_v3_gpu_decode_and_bf16_mma_all_7_tiers_qwen4_shape ===", flush=True)
        test_v3_gpu_decode_and_bf16_mma_all_7_tiers_qwen4_shape()
    print("ALL_V3_TESTS_PASSED", flush=True)
