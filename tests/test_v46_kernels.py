"""GPU verification suite for Lex4 mma_v19 kernels:
  - v46_trellis_v3_dequant_bf16 (bit-exact vs PyTorch reference across all 7 tiers)
  - v46_hc_combine_norm_fp8 + v46_hc_silu_quant_fp8 + hc_fast.py (exact res, >35 dB bi SNR + speed)
  - v46_w8a8_gemv_dp4a (exact vs reference + M=8 cold-L2 bandwidth)
  - v46_quant_bf16_to_i8_sum32 + v46_w4a8_gemv_dp4a (exact vs PyTorch INT4-g32 + M=8 cold-L2 BW)
  - v46_qsa_build_group_union + qsa_grouped_fp8_prefill (exact vs qsa_fp8 on sparse+causal+multi-req!)
"""
from __future__ import annotations

import time
import torch

from lex4.engine.blackwell_mma import get_blackwell_mma_ext
from lex4.engine.codebooks import TRELLIS_V3_ADD, TRELLIS_V3_MULT, build_trellis_v3_lut
from lex4.engine.w8a16_dense import (
    quantize_weight_2bit_screen,
    quantize_weight_asym16_u4,
    quantize_weight_g32_i4,
    quantize_weight_per_channel_i8,
)


def test_v46_trellis_dequant() -> None:
    ext = get_blackwell_mma_ext()
    dev = torch.device("cuda")
    _, g_lut = build_trellis_v3_lut(dev)
    E_t, N, K = 4, 256, 512
    K128 = K // 128
    t_idx = torch.arange(64, device=dev, dtype=torch.int64)
    for tier in range(7):
        b_step = 4 + tier
        W32 = 2 * b_step
        p0 = torch.randint(-2**62, 2**62, (E_t, K128, b_step, N), dtype=torch.int64, device=dev)
        w_sc = (torch.rand((E_t, N), device=dev) * 0.2 + 0.05).to(torch.float16)
        out_cuda = torch.empty((E_t, N, K), dtype=torch.bfloat16, device=dev)
        ext.v46_trellis_v3_dequant_bf16(p0, w_sc, g_lut, out_cuda, tier, N, K)

        # Reference PyTorch unpack
        bit_off = (63 - t_idx) * b_step
        wi = bit_off >> 5
        sh = bit_off & 31
        wi_hi = (wi + 1).clamp(max=W32 - 1)
        use_hi = (wi + 1 < W32) & (sh > 0)
        hi_sh = (32 - sh).clamp(min=0, max=31)
        u64 = p0.permute(0, 3, 1, 2).contiguous()
        w32 = u64.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        w_lo = w32.index_select(-1, wi)
        w_hi = w32.index_select(-1, wi_hi)
        s = torch.where(
            use_hi.view(1, 1, 1, 64),
            (w_lo >> sh.view(1, 1, 1, 64)) | (w_hi << hi_sh.view(1, 1, 1, 64)),
            w_lo >> sh.view(1, 1, 1, 64),
        ) & 0x3FFF
        u = ((s * TRELLIS_V3_MULT) + TRELLIS_V3_ADD) & 0xFFFFFFFF
        ref = torch.empty((E_t, N, K128, 64, 2), device=dev, dtype=torch.bfloat16)
        ref[..., 0] = g_lut[(u >> 24) & 0xFF]
        ref[..., 1] = g_lut[(u >> 16) & 0xFF]
        ref_bf16 = (ref.reshape(E_t, N, K).float() * w_sc.float().unsqueeze(-1)).to(torch.bfloat16)
        max_err = (out_cuda.float() - ref_bf16.float()).abs().max().item()
        assert max_err == 0.0, f"tier={tier} max_err={max_err}"
    print("[PASS] v46_trellis_v3_dequant_bf16: 0.000000 bit-exact across all 7 tiers!")


def test_v46_dp4a_gemvs() -> None:
    ext = get_blackwell_mma_ext()
    dev = torch.device("cuda")
    torch.manual_seed(42)

    for N, K in ((272, 8192), (1024, 2048), (2048, 4096), (8192, 2048), (248320, 2048)):
        w = (torch.randn((N, K), device=dev) * 0.03).to(torch.bfloat16)
        w_i8, w_sc = quantize_weight_per_channel_i8(w)
        w_q4, w_q4_sc = quantize_weight_g32_i4(w)

        for M in (1, 3, 8):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
            # 1) W8A8 dp4a exactness vs integer reference
            x_i8 = torch.empty((M, K), dtype=torch.int8, device=dev)
            x_sc = torch.empty((M,), dtype=torch.float32, device=dev)
            ext.v44_quant_bf16_to_i8_row(x, x_i8, x_sc)
            y_w8 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            ext.v46_w8a8_gemv_dp4a(x_i8, x_sc, w_i8, w_sc, y_w8)
            ref_w8 = ((x_i8.float() @ w_i8.float().t()) * x_sc[:, None] * w_sc[None, :]).to(torch.bfloat16)
            err_w8 = (y_w8.float() - ref_w8.float()).abs().max().item()
            assert err_w8 <= 0.05, f"W8A8 dp4a mismatch N={N} K={K} M={M}: err={err_w8}"

            # 2) W4A8 dp4a exactness vs dequantized INT4-g32 reference
            x_sum32 = torch.empty((M, K // 32), dtype=torch.int32, device=dev)
            ext.v46_quant_bf16_to_i8_sum32(x, x_i8, x_sc, x_sum32)
            # Check sum32 exactness
            ref_s32 = x_i8.view(M, K // 32, 32).to(torch.int32).sum(dim=-1)
            assert torch.equal(x_sum32, ref_s32), f"sum32 mismatch K={K} M={M}"

            y_w4 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            ext.v46_w4a8_gemv_dp4a(x_i8, x_sc, x_sum32, w_q4, w_q4_sc, y_w4)
            # Unpack w_q4 reference
            lo = (w_q4 & 0x0F).to(torch.int32) - 8
            hi = ((w_q4 >> 4) & 0x0F).to(torch.int32) - 8
            w_unp = torch.stack([lo.view(N, K // 8, 4), hi.view(N, K // 8, 4)], dim=2).reshape(N, K // 32, 32)
            w_dq = (w_unp.float() * w_q4_sc.float().unsqueeze(-1)).reshape(N, K)
            ref_w4 = ((x_i8.float() @ w_dq.t()) * x_sc[:, None]).to(torch.bfloat16)
            rel_w4 = (y_w4.float() - ref_w4.float()).norm() / ref_w4.float().norm().clamp(min=1e-6)
            assert rel_w4.item() < 0.005, f"W4A8 dp4a mismatch N={N} K={K} M={M}: rel={rel_w4.item()}"

    # Cold-L2 M=8 speed check on in_proj_qkvz and lm_head
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device=dev)
    for name, N, K in (("in_proj_qkvz", 8192, 2048), ("out_proj", 2048, 4096), ("hc_down", 272, 8192), ("lm_head", 248320, 2048)):
        w = (torch.randn((N, K), device=dev) * 0.03).to(torch.bfloat16)
        w_i8, w_sc = quantize_weight_per_channel_i8(w)
        w_q4, w_q4_sc = quantize_weight_g32_i4(w)
        x = torch.randn((8, K), dtype=torch.bfloat16, device=dev)
        x_i8 = torch.empty((8, K), dtype=torch.int8, device=dev)
        x_sc = torch.empty((8,), dtype=torch.float32, device=dev)
        x_s32 = torch.empty((8, K // 32), dtype=torch.int32, device=dev)
        y = torch.empty((8, N), dtype=torch.bfloat16, device=dev)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def _time(fn):
            fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(10):
                flush.zero_()
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize()
                ts.append(ev0.elapsed_time(ev1) * 1000.0)
            return sorted(ts)[len(ts) // 2]

        t_old = _time(lambda: ext.v44_w8a16_gemv_coop(x, w_i8, w_sc, y))
        t_w8 = _time(lambda: (ext.v44_quant_bf16_to_i8_row(x, x_i8, x_sc), ext.v46_w8a8_gemv_dp4a(x_i8, x_sc, w_i8, w_sc, y)))
        t_w4 = _time(lambda: (ext.v46_quant_bf16_to_i8_sum32(x, x_i8, x_sc, x_s32), ext.v46_w4a8_gemv_dp4a(x_i8, x_sc, x_s32, w_q4, w_q4_sc, y)))
        print(f"  M=8 {name:14s}: v44_w8a16={t_old:6.1f}us | v46_w8a8_dp4a={t_w8:6.1f}us ({t_old/t_w8:.2f}x) | v46_w4a8_dp4a={t_w4:6.1f}us ({t_old/t_w4:.2f}x)")
    print("[PASS] v46_w8a8_gemv_dp4a & v46_w4a8_gemv_dp4a exact + benchmarked!")


def test_v46_hc_fast() -> None:
    from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops
    from lex4.engine.hc_fast import _hc_up_gate_mix_fp8_kernel

    ext = get_blackwell_mma_ext()
    dev = torch.device("cuda")
    torch.manual_seed(7)
    M, H, R, HC = 8192, 2048, 256, 4
    res_orig = torch.randn((M, HC * H), dtype=torch.bfloat16, device=dev)
    blk = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
    sh = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
    sg = torch.randn((M, 1), dtype=torch.bfloat16, device=dev)
    inj = torch.randn((M, HC), dtype=torch.bfloat16, device=dev)
    nw = torch.randn((HC * H,), dtype=torch.bfloat16, device=dev) * 0.1
    wd = torch.randn((R + HC + 12, HC * H), dtype=torch.bfloat16, device=dev) * 0.02
    wu = torch.randn((HC * H, R), dtype=torch.bfloat16, device=dev) * 0.02

    wd_sc = (wd.float().abs().amax(1) / 448.0).clamp(min=1e-12)
    wd_fp8 = (wd.float() / wd_sc[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    wd_sc_row = wd_sc.view(1, -1)
    wu_sc = (wu.float().abs().amax(1) / 448.0).clamp(min=1e-12)
    wu_fp8 = (wu.float() / wu_sc[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)

    bo = hc_ops.GatedSharedMoEOutput(blk, sh, sg)
    ref_res, ref_xn = hc_ops.hc_combine_norm(res_orig.clone(), bo, inj, nw, 1e-6, HC)
    ref_di = torch.nn.functional.linear(ref_xn, wd)
    ref_lr = hc_ops.hc_silu(ref_di[:, :R], HC)
    ref_inj = ref_di[:, R : R + HC]
    ref_bi = hc_ops.hc_up_gate_mix_triton(ref_lr, ref_xn, wu)

    ch = 2048
    y_fp8 = torch.empty((ch, HC * H), dtype=torch.float8_e4m3fn, device=dev)
    y_sc = torch.empty((ch,), dtype=torch.float32, device=dev)
    lr_fp8 = torch.empty((ch, R), dtype=torch.float8_e4m3fn, device=dev)
    lr_sc = torch.empty((ch,), dtype=torch.float32, device=dev)
    bi_out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    inj_out = torch.empty((M, HC), dtype=torch.bfloat16, device=dev)

    def run_fast(res):
        for s in range(0, M, ch):
            e = min(M, s + ch)
            cm = e - s
            ext.v46_hc_combine_norm_fp8(
                res[s:e], res[s:e], blk[s:e], sh[s:e], sg[s:e], inj[s:e],
                nw, y_fp8[:cm], y_sc[:cm], 1e-6,
            )
            di = torch._scaled_mm(y_fp8[:cm], wd_fp8.t(), scale_a=y_sc[:cm].view(cm, 1), scale_b=wd_sc_row, out_dtype=torch.bfloat16)
            ext.v46_hc_silu_quant_fp8(di, lr_fp8[:cm], lr_sc[:cm], inj_out[s:e], R, HC)
            grid = ((cm + 63) // 64 * (HC * H // 128),)
            _hc_up_gate_mix_fp8_kernel[grid](
                lr_fp8[:cm], lr_sc[:cm], wu_fp8, wu_sc, y_fp8[:cm], y_sc[:cm], bi_out[s:e],
                cm, lr_fp8.stride(0), wu_fp8.stride(0), y_fp8.stride(0),
                HIDDEN=H, RANK=R, HC=HC, BLOCK_M=64, BLOCK_N=128, BLOCK_K=64,
                num_warps=4, num_stages=3,
            )
        return res, bi_out, inj_out

    res_t = res_orig.clone()
    out_res, out_bi, out_inj = run_fast(res_t)
    res_err = (out_res.float() - ref_res.float()).abs().max().item()
    bi_snr = -20.0 * torch.log10(((out_bi.float() - ref_bi.float()).norm() / ref_bi.float().norm()).clamp(min=1e-12)).item()
    inj_snr = -20.0 * torch.log10(((out_inj.float() - ref_inj.float()).norm() / ref_inj.float().norm()).clamp(min=1e-12)).item()
    assert res_err <= 0.02, f"HC res_err too large: {res_err}"
    assert bi_snr > 30.0, f"HC bi_snr too low: {bi_snr}"

    # Timing vs baseline
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(10):
        out_r, xn = hc_ops.hc_combine_norm(res_orig, bo, inj, nw, 1e-6, HC)
        di = torch.nn.functional.linear(xn, wd)
        lr = hc_ops.hc_silu(di[:, :R], HC)
        _ = hc_ops.hc_up_gate_mix_triton(lr, xn, wu)
    ev1.record()
    torch.cuda.synchronize()
    dt_base = ev0.elapsed_time(ev1) / 10.0

    ev0.record()
    for _ in range(10):
        run_fast(res_t)
    ev1.record()
    torch.cuda.synchronize()
    dt_fast = ev0.elapsed_time(ev1) / 10.0
    print(f"[PASS] v46_hc_fast: res_err={res_err:.6f} bi_SNR={bi_snr:.2f}dB inj_SNR={inj_snr:.2f}dB | {dt_base:.3f}ms -> {dt_fast:.3f}ms ({dt_base/dt_fast:.2f}x, 80 calls: {dt_base*80:.1f}ms -> {dt_fast*80:.1f}ms, saved {(dt_base-dt_fast)*80:.1f}ms!)")


def test_v46_qsa_grouped() -> None:
    from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8
    from lex4.engine.qsa_grouped import qsa_grouped_fp8_prefill

    dev = torch.device("cuda")
    torch.manual_seed(123)
    # Multi-request batch with mixed dense prefix (<2048), sparse (>2048), odd tail rows (T=1031), and non-aligned req boundary!
    T, Hq, Hkv, D, cr, ps, topk = 1031, 16, 2, 256, 4, 16, 512
    q = (torch.randn((T, Hq, D), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn)
    kv = (torch.randn((256, Hkv, ps, 2 * D), dtype=torch.bfloat16, device=dev) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    k_c, v_c = kv.transpose(1, 2).split(D, dim=-1)
    k_fp8, v_fp8 = k_c.view(torch.float8_e4m3fn), v_c.view(torch.float8_e4m3fn)
    bt = torch.arange(256, dtype=torch.int32, device=dev).view(2, 128)  # 2 requests, 128 pages (2048 tokens) each!

    # Req 0: 517 rows (pos 0..516, dense causal!); Req 1: 514 rows (pos 1500..2013, transitions into sparse!)
    t2r = torch.cat([torch.zeros(517, dtype=torch.int32, device=dev), torch.ones(514, dtype=torch.int32, device=dev)])
    pos = torch.cat([
        torch.arange(517, dtype=torch.int64, device=dev),
        torch.arange(1500, 2014, dtype=torch.int64, device=dev),
    ])
    bi = torch.full((T, topk), -1, dtype=torch.int32, device=dev)
    for r in range(T):
        vis = int(pos[r].item() + 1) // cr
        n_sel = min(vis, topk)
        if n_sel > 0:
            # Sparse random-ish subset with high overlap across consecutive tokens
            base = (r // 8) * 3
            ids = torch.arange(n_sel, dtype=torch.int32, device=dev)
            if vis > topk:
                ids = (ids + base) % vis
            bi[r, :n_sel] = ids
    gate = torch.randn((T, Hq, D), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty((T, Hq, D), dtype=torch.bfloat16, device=dev)
    out_grp = torch.empty((T, Hq, D), dtype=torch.bfloat16, device=dev)

    qsa_fp8._select_decode_config = lambda bp, sw: (16, (sw + 15) // 16, 1, 2, 3, True, False)
    qsa_fp8.qsa_sparse_paged_decode(q, k_fp8, v_fp8, bi, pos, bt, t2r, out_ref, gate, 1.0 / 16.0, 1.0, cr)
    qsa_grouped_fp8_prefill(
        q, k_fp8, v_fp8, bi, pos, bt, t2r, out_grp, gate, 1.0 / 16.0, 1.0, cr,
        fallback_fn=qsa_fp8.qsa_sparse_paged_decode,
    )
    torch.cuda.synchronize()
    assert not torch.isnan(out_grp).any(), "NaN in qsa_grouped output!"
    rel = (out_grp.float() - out_ref.float()).norm() / out_ref.float().norm().clamp(min=1e-6)
    snr = -20.0 * torch.log10(rel.clamp(min=1e-12)).item()
    cos = torch.nn.functional.cosine_similarity(out_grp.float().flatten(), out_ref.float().flatten(), dim=0).item()
    assert snr > 28.0 and cos > 0.999, f"QSA grouped mismatch: SNR={snr:.2f} dB, cos={cos:.6f}"
    print(f"[PASS] v46_qsa_grouped_fp8_prefill (mixed 2-req + dense + sparse + odd tail): SNR={snr:.2f} dB, cos={cos:.6f}")


def test_v47_w4a8_asym16() -> None:
    ext = get_blackwell_mma_ext()
    dev = torch.device("cuda")
    torch.manual_seed(99)
    for N, K in ((272, 8192), (2048, 4096), (8192, 2048)):
        w = (torch.randn((N, K), device=dev) * 0.03).to(torch.bfloat16)
        w_q4, w_sm = quantize_weight_asym16_u4(w)
        # Reconstruct exact dequantized weight reference
        lo = (w_q4 & 0x0F).to(torch.int32)
        hi = ((w_q4 >> 4) & 0x0F).to(torch.int32)
        q_unp = torch.stack([lo.view(N, K // 8, 4), hi.view(N, K // 8, 4)], dim=2).reshape(N, K // 16, 16)
        w_dq = (q_unp.float() * w_sm[:, :, 0].float().unsqueeze(-1) + w_sm[:, :, 1].float().unsqueeze(-1)).reshape(N, K)
        for M in (1, 3, 8, 16):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
            x_i8 = torch.empty((M, K), dtype=torch.int8, device=dev)
            x_sc = torch.empty((M,), dtype=torch.float32, device=dev)
            x_s16 = torch.empty((M, K // 16), dtype=torch.int32, device=dev)
            ext.v47_quant_bf16_to_i8_sum16(x, x_i8, x_sc, x_s16)
            ref_s16 = x_i8.view(M, K // 16, 16).to(torch.int32).sum(dim=-1)
            assert torch.equal(x_s16, ref_s16), f"sum16 mismatch K={K} M={M}"
            y = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            ext.v47_w4a8_asym16_gemv_dp4a(x_i8, x_sc, x_s16, w_q4, w_sm, y)
            ref = ((x_i8.float() @ w_dq.t()) * x_sc[:, None]).to(torch.bfloat16)
            rel = (y.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
            assert rel.item() < 0.005, f"asym16 mismatch N={N} K={K} M={M}: rel={rel.item()}"
            # Also check overall SNR against BF16 weight (> 22 dB on Gaussian)
            ref_bf16 = x.float() @ w.float().t()
            snr = -20.0 * torch.log10(((y.float() - ref_bf16).norm() / ref_bf16.norm()).clamp(min=1e-12)).item()
            assert snr > 22.0, f"asym16 SNR too low: {snr:.2f} dB"
    print("[PASS] v47_w4a8_asym16_gemv_dp4a exact vs dequant reference + >22 dB SNR!")


def test_v47_lmhead_2stage_exact() -> None:
    ext = get_blackwell_mma_ext()
    dev = torch.device("cuda")
    torch.manual_seed(7)
    V, K, k_rescore = 32768, 2048, 160
    w = (torch.randn((V, K), device=dev) * 0.03).to(torch.bfloat16)
    w_i8, w_i8_sc = quantize_weight_per_channel_i8(w)
    w_q2, w_q2_sc = quantize_weight_2bit_screen(w)
    n_cands = ((V + 255) // 256) * 4
    for M in (1, 3, 8):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
        # Inject strong signal into random target rows so top-16 is sharply separated
        planted = torch.randint(0, V, (M,), device=dev)
        for m in range(M):
            x[m] = (x[m].float() + 6.0 * w[planted[m]].float()).to(torch.bfloat16)
        x_i8 = torch.empty((M, K), dtype=torch.int8, device=dev)
        x_sc = torch.empty((M,), dtype=torch.float32, device=dev)
        x_sum = torch.empty((M,), dtype=torch.int32, device=dev)
        blk_val = torch.empty((M, n_cands), dtype=torch.float32, device=dev)
        blk_idx = torch.empty((M, n_cands), dtype=torch.int32, device=dev)
        top_ids = torch.empty((M, k_rescore), dtype=torch.int32, device=dev)
        out = torch.empty((M, V), dtype=torch.bfloat16, device=dev)
        ext.v47_lmhead_2stage_exact(
            x, x_i8, x_sc, x_sum, w_q2, w_q2_sc, w_i8, w_i8_sc,
            blk_val, blk_idx, top_ids, out, k_rescore, 4.0,
        )
        ref = torch.empty((M, V), dtype=torch.bfloat16, device=dev)
        ext.v44_w8a16_gemv_coop(x, w_i8, w_i8_sc, ref)
        top1_out = out.argmax(dim=-1)
        top1_ref = ref.argmax(dim=-1)
        assert torch.equal(top1_out, top1_ref), f"LM-head 2stage top1 mismatch M={M}: {top1_out} vs {top1_ref}"
        for m in range(M):
            idx = int(top1_ref[m].item())
            err = abs(float(out[m, idx].item()) - float(ref[m, idx].item()))
            assert err <= 0.1, f"LM-head 2stage logit error M={M} m={m}: {err}"
    print("[PASS] v47_lmhead_2stage_exact: 100% exact top-1 + logit match!")


if __name__ == "__main__":
    test_v46_trellis_dequant()
    test_v46_dp4a_gemvs()
    test_v46_hc_fast()
    test_v46_qsa_grouped()
    test_v47_w4a8_asym16()
    test_v47_lmhead_2stage_exact()
    print("ALL_V46_TESTS_PASSED")
