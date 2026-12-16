"""Unit + GB10 GPU parity & speed tests for v48 OCP MXFP8 decode GEMV kernels & hooks."""
from __future__ import annotations

import math
import unittest

import torch

HAS_CUDA = torch.cuda.is_available()


def _ref_ue8m0_to_f32(u8: torch.Tensor) -> torch.Tensor:
    u32 = u8.to(torch.int32)
    bits = torch.where(u32 == 0, torch.full_like(u32, 0x00400000), u32 << 23)
    return bits.view(torch.float32)


def _ref_dequant_mxfp8(w_fp8: torch.Tensor, w_sc_u8: torch.Tensor) -> torch.Tensor:
    N, K = w_fp8.shape
    wf = w_fp8.to(torch.float32).view(N, K // 32, 32)
    sc = _ref_ue8m0_to_f32(w_sc_u8).unsqueeze(-1)
    return (wf * sc).view(N, K)


def _ref_swizzle_scale(sf: torch.Tensor, M: int, K: int) -> torch.Tensor:
    num_m_tiles = (M + 127) // 128
    num_k_tiles = (K + 127) // 128
    sf_padded = torch.zeros((num_m_tiles * 128, num_k_tiles * 4), dtype=sf.dtype, device=sf.device)
    sf_padded[:M, : K // 32] = sf
    return sf_padded.view(num_m_tiles, 4, 32, num_k_tiles, 4).transpose(1, 3).contiguous().view(-1)


def _make_mxfp8_weight(N: int, K: int, device: torch.device, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_f = (torch.randn((N, K), generator=g, dtype=torch.float32) * 0.15).to(device)
    # Vary block scales strongly across rows/cols (including sub-1 and >1 powers of two)
    block_mult = torch.exp2(torch.randint(-6, 5, (N, K // 32), generator=g, dtype=torch.int32).float()).to(device)
    w_blk = w_f.view(N, K // 32, 32) * block_mult.unsqueeze(-1)
    amax = w_blk.abs().amax(dim=-1).clamp(min=1e-30)
    sb = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    sc_u8 = sb.to(torch.uint8).contiguous()
    descale = torch.exp2(sb - 127.0).unsqueeze(-1)
    w_fp8 = (w_blk / descale).view(N, K).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, sc_u8


@unittest.skipUnless(HAS_CUDA, "CUDA required")
class TestMxfp8DecodeGemv(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from lex4.engine.blackwell_mma import get_blackwell_mma_ext

        cls.ext = get_blackwell_mma_ext()
        cls.dev = torch.device("cuda")

    def test_dequant_bf16_bit_exact(self) -> None:
        for N, K in ((128, 128), (1856, 5120), (8192, 4096)):
            w_fp8, w_sc = _make_mxfp8_weight(N, K, self.dev, seed=N + K)
            # Also inject u8=0 boundary blocks to verify subnormal 2^-127 path
            w_sc[0, 0] = 0
            w_fp8[0, :32] = 0
            out = torch.empty((N, K), dtype=torch.bfloat16, device=self.dev)
            self.ext.v48_mxfp8_dequant_bf16(w_fp8, w_sc, out)
            ref = _ref_dequant_mxfp8(w_fp8, w_sc).to(torch.bfloat16)
            max_diff = (out.float() - ref.float()).abs().max().item()
            self.assertLessEqual(max_diff, 1e-6, f"dequant mismatch for ({N},{K}): {max_diff}")

    def test_w8a16_gemv_parity_all_shapes(self) -> None:
        shapes = [
            (128, 128),
            (512, 1024),
            (1856, 5120),
            (5120, 2304),
            (4608, 5120),
            (5120, 8192),
            (25600, 6144),
        ]
        for N, K in shapes:
            w_fp8, w_sc = _make_mxfp8_weight(N, K, self.dev, seed=N * 7 + K)
            w_ref = _ref_dequant_mxfp8(w_fp8, w_sc)
            for M in (1, 2, 3, 4, 5, 7, 8, 16, 20):
                x = torch.randn((M, K), dtype=torch.bfloat16, device=self.dev) * 0.5
                y = torch.empty((M, N), dtype=torch.bfloat16, device=self.dev)
                self.ext.v48_mxfp8_w8a16_gemv_coop(x, w_fp8, w_sc, y)
                ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
                cos = torch.nn.functional.cosine_similarity(
                    y.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                rel = (y.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
                self.assertGreater(cos, 0.99995, f"w8a16 cos={cos} for M={M}, N={N}, K={K}")
                self.assertLess(rel, 5e-3, f"w8a16 rel={rel} for M={M}, N={N}, K={K}")

    def test_w8a8_gemv_swizzled_and_2d_parity(self) -> None:
        shapes = [
            (128, 128),
            (640, 1280),
            (1856, 5120),
            (36864, 1280),
            (5120, 8192),
        ]
        for N, K in shapes:
            w_fp8, w_sc = _make_mxfp8_weight(N, K, self.dev, seed=N * 13 + K)
            w_ref = _ref_dequant_mxfp8(w_fp8, w_sc)
            for M in (1, 2, 4, 5, 8, 16, 35, 130):
                x_fp8, x_sc_2d = _make_mxfp8_weight(M, K, self.dev, seed=M * 31 + K)
                x_sc_sw = _ref_swizzle_scale(x_sc_2d, M=M, K=K)
                x_ref = _ref_dequant_mxfp8(x_fp8, x_sc_2d)
                ref = (x_ref @ w_ref.t()).to(torch.bfloat16)

                y_sw = torch.empty((M, N), dtype=torch.bfloat16, device=self.dev)
                self.ext.v48_mxfp8_w8a8_gemv_coop(x_fp8, x_sc_sw, w_fp8, w_sc, y_sw, True)
                y_2d = torch.empty((M, N), dtype=torch.bfloat16, device=self.dev)
                self.ext.v48_mxfp8_w8a8_gemv_coop(x_fp8, x_sc_2d, w_fp8, w_sc, y_2d, False)

                # Swizzled and 2D paths must be bit-identical
                self.assertTrue(torch.equal(y_sw, y_2d), f"swizzled != 2d for M={M}, N={N}, K={K}")
                cos = torch.nn.functional.cosine_similarity(
                    y_sw.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                rel = (y_sw.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
                self.assertGreater(cos, 0.99995, f"w8a8 cos={cos} for M={M}, N={N}, K={K}")
                self.assertLess(rel, 5e-3, f"w8a8 rel={rel} for M={M}, N={N}, K={K}")

    def test_bmm_w8a16_wo_a_parity(self) -> None:
        G, N, K = 8, 1024, 4096
        w_fp8, w_sc = _make_mxfp8_weight(G * N, K, self.dev, seed=4242)
        w_ref = _ref_dequant_mxfp8(w_fp8, w_sc).view(G, N, K)
        for M in (1, 2, 4, 5, 8, 16):
            x = torch.randn((M, G, K), dtype=torch.bfloat16, device=self.dev) * 0.5
            y = torch.empty((M, G, N), dtype=torch.bfloat16, device=self.dev)
            self.ext.v48_mxfp8_bmm_w8a16_gemv_coop(x, w_fp8, w_sc, y)
            ref = torch.bmm(x.float().transpose(0, 1), w_ref.transpose(1, 2)).transpose(0, 1).to(torch.bfloat16)
            cos = torch.nn.functional.cosine_similarity(
                y.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            rel = (y.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
            self.assertGreater(cos, 0.99995, f"bmm cos={cos} for M={M}")
            self.assertLess(rel, 5e-3, f"bmm rel={rel} for M={M}")

    def test_vllm_flashinfer_cutlass_parity(self) -> None:
        try:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
                swizzle_mxfp8_scale,
            )
            from vllm.utils import flashinfer as vllm_flashinfer
        except Exception:
            self.skipTest("vLLM FlashInfer MXFP8 not installed")

        for N, K in ((1856, 5120), (36864, 1280), (5120, 8192)):
            w_fp8, w_sc_2d = _make_mxfp8_weight(N, K, self.dev, seed=N + 11)
            w_sc_sw = swizzle_mxfp8_scale(w_sc_2d, M=N, K=K).contiguous()
            x = torch.randn((5, K), dtype=torch.bfloat16, device=self.dev) * 0.5
            xq, xsc = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            ref_fi = vllm_flashinfer.mm_mxfp8(
                xq, w_fp8.t(), xsc, w_sc_sw, out_dtype=torch.bfloat16, backend="cutlass"
            )
            y_w8a8 = torch.empty((5, N), dtype=torch.bfloat16, device=self.dev)
            self.ext.v48_mxfp8_w8a8_gemv_coop(xq, xsc, w_fp8, w_sc_2d, y_w8a8, True)
            cos = torch.nn.functional.cosine_similarity(
                y_w8a8.float().flatten(), ref_fi.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.9999, f"FlashInfer CUTLASS parity cos={cos} for ({N},{K})")

    def test_w4_dequant_and_bmm_dp4a_parity(self) -> None:
        from lex4.engine.w8a16_dense import quantize_weight_asym16_u4, quantize_weight_g32_i4

        # 1. Dequant sym32 & asym16 vs exact BF16 matmul reference
        for N, K in ((512, 1024), (8192, 4096)):
            w = torch.randn((N, K), device=self.dev, dtype=torch.bfloat16) * 0.15
            w_q4, w_sc = quantize_weight_g32_i4(w)
            w_dq = torch.empty((N, K), device=self.dev, dtype=torch.bfloat16)
            self.ext.v48_w4_g32_dequant_bf16(w_q4, w_sc, w_dq)
            cos32 = torch.nn.functional.cosine_similarity(w.float().flatten(), w_dq.float().flatten(), dim=0).item()
            self.assertGreater(cos32, 0.994, f"g32 dequant cos={cos32}")

            w_qa, w_sm = quantize_weight_asym16_u4(w)
            w_dqa = torch.empty((N, K), device=self.dev, dtype=torch.bfloat16)
            self.ext.v48_w4_asym16_dequant_bf16(w_qa, w_sm, w_dqa)
            cos16 = torch.nn.functional.cosine_similarity(w.float().flatten(), w_dqa.float().flatten(), dim=0).item()
            self.assertGreater(cos16, 0.997, f"asym16 dequant cos={cos16}")

            # Verify dequant matches DP4A GEMV on random x (must be > 0.9995!)
            x = torch.randn((5, K), device=self.dev, dtype=torch.bfloat16) * 0.5
            xi8 = torch.empty((5, K), device=self.dev, dtype=torch.int8)
            xsc = torch.empty((5,), device=self.dev, dtype=torch.float32)
            xs32 = torch.empty((5, K // 32), device=self.dev, dtype=torch.int32)
            y32 = torch.empty((5, N), device=self.dev, dtype=torch.bfloat16)
            self.ext.v46_quant_bf16_to_i8_sum32(x, xi8, xsc, xs32)
            self.ext.v46_w4a8_gemv_dp4a(xi8, xsc, xs32, w_q4, w_sc, y32)
            ref32 = (x.float() @ w_dq.float().t()).to(torch.bfloat16)
            c32 = torch.nn.functional.cosine_similarity(y32.float().flatten(), ref32.float().flatten(), dim=0).item()
            self.assertGreater(c32, 0.9995, f"g32 dp4a vs dequant cos={c32}")

            xs16 = torch.empty((5, K // 16), device=self.dev, dtype=torch.int32)
            y16 = torch.empty((5, N), device=self.dev, dtype=torch.bfloat16)
            self.ext.v47_quant_bf16_to_i8_sum16(x, xi8, xsc, xs16)
            self.ext.v47_w4a8_asym16_gemv_dp4a(xi8, xsc, xs16, w_qa, w_sm, y16)
            ref16 = (x.float() @ w_dqa.float().t()).to(torch.bfloat16)
            c16 = torch.nn.functional.cosine_similarity(y16.float().flatten(), ref16.float().flatten(), dim=0).item()
            self.assertGreater(c16, 0.9995, f"asym16 dp4a vs dequant cos={c16}")

        # 2. Grouped BMM W4A8 DP4A (wo_a [8, 1024, 4096]) parity across M=1,2,4,5,8,12
        G, N, K = 8, 1024, 4096
        w = torch.randn((G * N, K), device=self.dev, dtype=torch.bfloat16) * 0.15
        w_q4, w_sc = quantize_weight_g32_i4(w)
        w_dq = torch.empty((G * N, K), device=self.dev, dtype=torch.bfloat16)
        self.ext.v48_w4_g32_dequant_bf16(w_q4, w_sc, w_dq)
        for M in (1, 2, 4, 5, 8, 12):
            x = torch.randn((M, G, K), device=self.dev, dtype=torch.bfloat16) * 0.5
            mg = M * G
            xi8 = torch.empty((mg, K), device=self.dev, dtype=torch.int8)
            xsc = torch.empty((mg,), device=self.dev, dtype=torch.float32)
            xs32 = torch.empty((mg, K // 32), device=self.dev, dtype=torch.int32)
            y = torch.empty((M, G, N), device=self.dev, dtype=torch.bfloat16)
            self.ext.v46_quant_bf16_to_i8_sum32(x.view(mg, K), xi8, xsc, xs32)
            self.ext.v48_w4a8_bmm_gemv_dp4a(xi8, xsc, xs32, w_q4, w_sc, y)
            ref = torch.bmm(x.float().transpose(0, 1), w_dq.view(G, N, K).float().transpose(1, 2)).transpose(0, 1).to(torch.bfloat16)
            cb = torch.nn.functional.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
            self.assertGreater(cb, 0.9995, f"bmm w4a8 dp4a cos={cb} for M={M}")

    def test_v49_engram_dequant_bit_exact(self) -> None:
        for N in (1, 16, 120, 1024):
            w_fp8, w_sc = _make_mxfp8_weight(N, 256, self.dev, seed=700 + N)
            w_sc[0, 0] = 0
            w_fp8[0, :32] = 0
            packed = torch.cat([w_fp8.view(torch.uint8), w_sc], dim=1).contiguous()
            out = torch.empty((N, 256), dtype=torch.bfloat16, device=self.dev)
            self.ext.v49_engram_dequant_bf16(packed, out)
            ref = _ref_dequant_mxfp8(w_fp8, w_sc).to(torch.bfloat16)
            md = (out.float() - ref.float()).abs().max().item()
            self.assertLessEqual(md, 1e-6, f"engram dequant mismatch N={N}: {md}")

    def test_v49_rht32_lut4_gemv_bmm_and_dequant_parity(self) -> None:
        from lex4.engine.mxfp8_gemv import quantize_weight_rht32_lut4

        # 1. Dense GEMV + dequant parity across DeepSeek-V4.1 shapes & M=1..12
        for N, K in ((512, 1280), (4608, 5120), (5120, 8192)):
            w = torch.randn((N, K), device=self.dev, dtype=torch.bfloat16) * 0.15
            w_q4, w_sc = quantize_weight_rht32_lut4(w)
            w_dq = torch.empty((N, K), device=self.dev, dtype=torch.bfloat16)
            self.ext.v49_rht32_lut4_dequant_bf16(w_q4, w_sc, w_dq)
            snr = 10.0 * math.log10(
                w.float().pow(2).mean().item() / max((w.float() - w_dq.float()).pow(2).mean().item(), 1e-12)
            )
            self.assertGreater(snr, 20.5, f"RHT-32 LUT4 weight SNR too low: {snr:.2f} dB")
            for M in (1, 2, 3, 4, 5, 8, 12):
                x = torch.randn((M, K), device=self.dev, dtype=torch.bfloat16) * 0.5
                y = torch.empty((M, N), device=self.dev, dtype=torch.bfloat16)
                self.ext.v49_rht32_lut4_w4a16_gemv_coop(x, w_q4, w_sc, y)
                ref = (x.float() @ w_dq.float().t()).to(torch.bfloat16)
                cos = torch.nn.functional.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.9998, f"rht32_lut4 gemv vs dequant cos={cos} for M={M} ({N},{K})")

        # 2. Grouped BMM (wo_a [8, 1024, 4096]) parity across M=1,3,5,8
        G, N, K = 8, 1024, 4096
        w = torch.randn((G * N, K), device=self.dev, dtype=torch.bfloat16) * 0.15
        w_q4, w_sc = quantize_weight_rht32_lut4(w)
        w_dq = torch.empty((G * N, K), device=self.dev, dtype=torch.bfloat16)
        self.ext.v49_rht32_lut4_dequant_bf16(w_q4, w_sc, w_dq)
        for M in (1, 3, 5, 8):
            x = torch.randn((M, G, K), device=self.dev, dtype=torch.bfloat16) * 0.5
            y = torch.empty((M, G, N), device=self.dev, dtype=torch.bfloat16)
            self.ext.v49_rht32_lut4_bmm_w4a16_gemv_coop(x, w_q4, w_sc, y)
            ref = torch.bmm(
                x.float().transpose(0, 1), w_dq.view(G, N, K).float().transpose(1, 2)
            ).transpose(0, 1).to(torch.bfloat16)
            cb = torch.nn.functional.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
            self.assertGreater(cb, 0.9998, f"rht32_lut4 bmm cos={cb} for M={M}")

    def test_v47_lmhead_zero_barrier_softmax_safe(self) -> None:
        from lex4.engine.w8a16_dense import quantize_weight_2bit_screen, quantize_weight_per_channel_i8

        V, K, M, k_rescore = 129280, 5120, 5, 256
        w = torch.randn((V, K), device=self.dev, dtype=torch.bfloat16) * 0.04
        # Inject realistic sharp logits on a few vocab IDs (simulating real LLM output distribution)
        x = torch.randn((M, K), device=self.dev, dtype=torch.bfloat16) * 0.5
        for m in range(M):
            w[100 + m * 17] = (x[m] * 0.18).to(torch.bfloat16)
            w[5000 + m * 31] = (x[m] * 0.14).to(torch.bfloat16)
        w_i8, w_sc = quantize_weight_per_channel_i8(w)
        w_q2, w_q2_sc = quantize_weight_2bit_screen(w)

        ref = torch.empty((M, V), device=self.dev, dtype=torch.bfloat16)
        self.ext.v44_w8a16_gemv_coop(x, w_i8, w_sc, ref)

        n_cands = ((V + 255) // 256) * 8
        out = torch.empty((M, V), device=self.dev, dtype=torch.bfloat16)
        x_i8 = torch.empty((M, K), device=self.dev, dtype=torch.int8)
        x_sc = torch.empty((M,), device=self.dev, dtype=torch.float32)
        x_sum = torch.empty((M,), device=self.dev, dtype=torch.int32)
        blk_val = torch.empty((M, n_cands), device=self.dev, dtype=torch.float32)
        blk_idx = torch.empty((M, n_cands), device=self.dev, dtype=torch.int32)
        top_ids = torch.empty((M, k_rescore), device=self.dev, dtype=torch.int32)
        self.ext.v47_lmhead_2stage_exact(
            x, x_i8, x_sc, x_sum, w_q2, w_q2_sc, w_i8, w_sc, blk_val, blk_idx, top_ids, out, k_rescore, 0.0
        )
        # 1. Top-1 must be 100% bit-exact
        self.assertTrue(torch.equal(ref.argmax(dim=-1), out.argmax(dim=-1)))
        # 2. Softmax KL at T=0.6 must be tiny (< 0.01)
        p_ref = torch.softmax(ref.float() / 0.6, dim=-1)
        lp_out = torch.log_softmax(out.float() / 0.6, dim=-1)
        lp_ref = torch.log_softmax(ref.float() / 0.6, dim=-1)
        kl = (p_ref * (lp_ref - lp_out)).sum(dim=-1).mean().item()
        self.assertLess(kl, 0.01, f"T=0.6 2-stage LM-head KL too large: {kl:.5f}")


if __name__ == "__main__":
    unittest.main()
