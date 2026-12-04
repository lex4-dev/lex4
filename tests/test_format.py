"""Unit tests for Lexicon v4 universal binary container format (.lex4) and codebooks."""
import os
import tempfile
import unittest

import numpy as np
import torch

from lex4.engine.codebooks import E8VoronoiCodec, SymVQCodec, build_trellis_l14_lut, ldlq_quantize_matrix, unpack_trellis_l14_soa_ref
from lex4.engine.format import (
    BLOCK_ALIGN,
    TRELLIS_TIER_SPECS,
    VERSION_TRELLIS,
    V4LayerFile,
    deserialize_matrix_payload,
    expert_payload_bytes,
    serialize_matrix_payload,
    write_v4_layer,
)


class TestLexiconV4FormatAndMath(unittest.TestCase):
    def test_v4_container_multi_architecture_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arch, H, I, E in [
                ("glm5_next_text", 4096, 2048, 8),
                ("qwen3_moe", 4096, 1536, 8),
                ("deepseek_v3", 7168, 2048, 8),
            ]:
                p = os.path.join(tmp, f"{arch}.lex4")
                blobs = []
                for e in range(E):
                    t1, t2 = e % 5, (e + 1) % 5
                    nb = expert_payload_bytes(H, I, t1, t2, group_size=0, scale_bytes=2)
                    blobs.append((t1, t2, bytes([(e * 13 + 7) & 0xFF]) * nb))
                cbs = {
                    0: (np.arange(512 * 8, dtype=np.uint8).reshape(512, 8), 0.01),
                    1: (np.arange(64 * 4, dtype=np.uint8).reshape(64, 4), 0.02),
                    2: (np.arange(256 * 4, dtype=np.uint8).reshape(256, 4), 0.03),
                    3: (np.arange(1024 * 4, dtype=np.uint8).reshape(1024, 4), 0.04),
                    4: (np.arange(64 * 2, dtype=np.uint8).reshape(64, 2), 0.05),
                }
                sin = np.ones(H, dtype=np.int8)
                smid = -np.ones(I, dtype=np.int8)
                write_v4_layer(
                    p,
                    model_arch=arch,
                    layer_index=23,
                    hidden_size=H,
                    intermediate_size=I,
                    num_experts=E,
                    top_k=8,
                    s_in=sin,
                    s_mid=smid,
                    codebooks_blob=cbs,
                    expert_blobs=blobs,
                )
                f = V4LayerFile(p, direct=False)
                try:
                    self.assertEqual(f.header.model_arch, arch)
                    self.assertEqual(f.header.data_offset % BLOCK_ALIGN, 0)
                    for em in f.header.experts:
                        self.assertEqual(em["offset"] % BLOCK_ALIGN, 0)
                    s_i, s_m = f.read_signs()
                    self.assertTrue(np.array_equal(s_i, sin))
                    self.assertTrue(np.array_equal(s_m, smid))
                    for tid in (0, 1, 2, 3, 4):
                        cb_got, sc_got = f.read_codebook(tid)
                        self.assertTrue(np.array_equal(cb_got, cbs[tid][0]))
                        self.assertAlmostEqual(sc_got, cbs[tid][1], places=6)
                    for e in range(E):
                        self.assertEqual(f.read_expert_raw(e), blobs[e][2])
                finally:
                    f.close()

    def test_ldlq_beats_noldlq_strictly(self):
        g = torch.Generator().manual_seed(7)
        K, M = 256, 128
        A = torch.randn((K, 32), generator=g)
        X = torch.randn((1024, 32), generator=g) @ A.t() + 0.3 * torch.randn((1024, K), generator=g)
        H = (X.t() @ X) / len(X)
        W = torch.randn((M, K), generator=g)
        c = SymVQCodec(4, 64, full_sign=True, fp8_lut=True, device="cpu")
        q_no, _ = ldlq_quantize_matrix(W, None, c.encode_decode, vec_dim=4, ldlq_block=8, group_size=128)
        e_no = (((W - q_no) @ H) * (W - q_no)).sum().item() / ((W @ H) * W).sum().item()
        _, e_ld = ldlq_quantize_matrix(W, H, c.encode_decode, vec_dim=4, ldlq_block=8, group_size=128)
        self.assertLess(e_ld, e_no * 0.5)
        # Also verify decoupled flush=128 + fast G=1 per-row refit & g=256 FP16 refit
        _, e_row = ldlq_quantize_matrix(W, H, c.encode_decode, vec_dim=4, ldlq_block=16, group_size=K, scale_dtype="fp16", refit_H=H)
        _, e_256 = ldlq_quantize_matrix(W, H, c.encode_decode, vec_dim=4, ldlq_block=16, group_size=256, scale_dtype="fp16", refit_H=H)
        self.assertLess(e_row, e_no * 0.6)
        self.assertLess(e_256, e_no * 0.6)

    def test_e8_half_bit_voronoi_bijection(self):
        g = torch.Generator().manual_seed(11)
        x = torch.randn((2048, 8), generator=g)
        for bpw in (1.5, 2.0, 2.5, 3.0):
            c = E8VoronoiCodec(bpw, device="cpu")
            qh, codes = c.encode_decode(x)
            self.assertTrue(bool((codes >= 0).all() and (codes < c.moduli).all()))
            mse = (x - qh).pow(2).mean().item()
            self.assertLess(mse, 0.25)

    def test_v2_tiled_bitpack_exact_roundtrip(self):
        from lex4.engine.kernels import (
            codebook_to_fp8_u8,
            pack_sym4d_10,
            pack_sym4d_12,
            pack_sym8d_16,
            reference_dequant_sym4d_10,
            reference_dequant_sym4d_12,
            reference_dequant_sym8d_16,
        )
        g = torch.Generator().manual_seed(42)
        N, K = 128, 256
        sc = (torch.rand((K // 128, N), generator=g) * 0.1 + 0.01).to(torch.float16)

        # Sym4D-10 (2.50 bpw)
        cb25_u8, s25 = codebook_to_fp8_u8(torch.rand((64, 4), generator=g) + 0.1)
        idx10 = torch.randint(0, 64, (N, K // 4), generator=g, dtype=torch.int32)
        sgn4 = (torch.randint(0, 2, (N, K), generator=g) * 2 - 1).float()
        p0, p1 = pack_sym4d_10(idx10, sgn4)
        self.assertEqual(tuple(p0.shape), (K // 64, N, 16))
        self.assertEqual(tuple(p1.shape), (K // 64, N))
        w_got = reference_dequant_sym4d_10(p0, p1, sc, cb25_u8, s25)
        w_exp = (
            cb25_u8.view(torch.float8_e4m3fn).float()[idx10].reshape(N, K)
            * sgn4 * s25 * sc.t().float().repeat_interleave(128, dim=1)
        )
        self.assertTrue(torch.allclose(w_got, w_exp, atol=1e-6))

        # Sym4D-12 (3.00 bpw)
        cb30_u8, s30 = codebook_to_fp8_u8(torch.rand((256, 4), generator=g) + 0.1)
        idx12 = torch.randint(0, 256, (N, K // 4), generator=g, dtype=torch.int32)
        p0_12, p1_12 = pack_sym4d_12(idx12, sgn4)
        self.assertEqual(tuple(p0_12.shape), (K // 64, N, 16))
        self.assertEqual(tuple(p1_12.shape), (K // 64, N))
        w_got12 = reference_dequant_sym4d_12(p0_12, p1_12, sc, cb30_u8, s30)
        w_exp12 = (
            cb30_u8.view(torch.float8_e4m3fn).float()[idx12].reshape(N, K)
            * sgn4 * s30 * sc.t().float().repeat_interleave(128, dim=1)
        )
        self.assertTrue(torch.allclose(w_got12, w_exp12, atol=1e-6))

        # Sym8D-16 (2.00 bpw, even parity)
        cb20_u8, s20 = codebook_to_fp8_u8(torch.rand((512, 8), generator=g) + 0.1)
        idx16 = torch.randint(0, 512, (N, K // 8), generator=g, dtype=torch.int32)
        sgn8 = (torch.randint(0, 2, (N, K), generator=g) * 2 - 1).float()
        sv = sgn8.view(N, K // 8, 8)
        odd = sv.prod(dim=-1) < 0
        sv[:, :, 7] = torch.where(odd, -sv[:, :, 7], sv[:, :, 7])
        c16 = pack_sym8d_16(idx16, sgn8)
        self.assertEqual(tuple(c16.shape), (K // 64, N, 8))
        w_got16 = reference_dequant_sym8d_16(c16, sc, cb20_u8, s20)
        w_exp16 = (
            cb20_u8.view(torch.float8_e4m3fn).float()[idx16].reshape(N, K)
            * sgn8 * s20 * sc.t().float().repeat_interleave(128, dim=1)
        )
        self.assertTrue(torch.allclose(w_got16, w_exp16, atol=1e-6))

        # Sym4D-14 (3.50 bpw)
        from lex4.engine.kernels import pack_sym4d_14, pack_sym2d_8, reference_dequant_sym4d_14, reference_dequant_sym2d_8
        cb35_u8, s35 = codebook_to_fp8_u8(torch.rand((1024, 4), generator=g) + 0.1)
        idx14 = torch.randint(0, 1024, (N, K // 4), generator=g, dtype=torch.int32)
        p0_14, p1_14, p2_14 = pack_sym4d_14(idx14, sgn4)
        self.assertEqual(tuple(p0_14.shape), (K // 64, N, 16))
        self.assertEqual(tuple(p1_14.shape), (K // 64, N))
        self.assertEqual(tuple(p2_14.shape), (K // 64, N))
        w_got14 = reference_dequant_sym4d_14(p0_14, p1_14, p2_14, sc, cb35_u8, s35)
        w_exp14 = (
            cb35_u8.view(torch.float8_e4m3fn).float()[idx14].reshape(N, K)
            * sgn4 * s35 * sc.t().float().repeat_interleave(128, dim=1)
        )
        self.assertTrue(torch.allclose(w_got14, w_exp14, atol=1e-6))

        # Sym2D-8 (4.00 bpw)
        cb40_u8, s40 = codebook_to_fp8_u8(torch.rand((64, 2), generator=g) + 0.1)
        idx8_2d = torch.randint(0, 64, (N, K // 2), generator=g, dtype=torch.int32)
        p0_2d = pack_sym2d_8(idx8_2d, sgn4)
        self.assertEqual(tuple(p0_2d.shape), (K // 64, N, 32))
        w_got2d = reference_dequant_sym2d_8(p0_2d, sc, cb40_u8, s40)
        w_exp2d = (
            cb40_u8.view(torch.float8_e4m3fn).float()[idx8_2d].reshape(N, K)
            * sgn4 * s40 * sc.t().float().repeat_interleave(128, dim=1)
        )
        self.assertTrue(torch.allclose(w_got2d, w_exp2d, atol=1e-6))

    def test_v42_trellis_v2_container_and_soa_roundtrip(self):
        """Verify Lexicon v4.2 Trellis-L14 `.lex4` v2 container + SOA roundtrip across all 5 tiers."""
        g_u8, g_f32, g_sc = build_trellis_l14_lut("cpu")
        self.assertEqual(tuple(g_u8.shape), (256,))
        self.assertEqual(tuple(g_f32.shape), (256,))
        self.assertGreater(g_sc, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "trellis_v2.lex4")
            H, I, E = 256, 128, 5
            rng = np.random.default_rng(123)
            blobs = []
            expected_fc1 = {}
            for e in range(E):
                t1, t2 = e, (e + 2) % 5
                w64_1, w64_2 = 4 + t1, 4 + t2
                p1 = rng.integers(-(1 << 62), (1 << 62), size=(H // 128, w64_1, 2 * I), dtype=np.int64)
                sc1 = (rng.random(2 * I) * 0.05 + 0.01).astype(np.float16)
                p2 = rng.integers(-(1 << 62), (1 << 62), size=(I // 128, w64_2, H), dtype=np.int64)
                sc2 = (rng.random(H) * 0.05 + 0.01).astype(np.float16)
                b1 = serialize_matrix_payload(2 * I, H, t1, p1, None, None, sc1, group_size=0, scale_bytes=2, codec="trellis_l14")
                b2 = serialize_matrix_payload(H, I, t2, p2, None, None, sc2, group_size=0, scale_bytes=2, codec="trellis_l14")
                self.assertEqual(len(b1) + len(b2), expert_payload_bytes(H, I, t1, t2, group_size=0, scale_bytes=2, codec="trellis_l14"))
                blobs.append((t1, t2, b1 + b2))
                expected_fc1[e] = (t1, p1, sc1)

            cbs = {tid: (g_u8.numpy(), g_sc) for tid in range(5)}
            sin = np.ones(H, dtype=np.int8)
            smid = -np.ones(I, dtype=np.int8)
            write_v4_layer(
                p,
                model_arch="glm5_next_text",
                layer_index=34,
                hidden_size=H,
                intermediate_size=I,
                num_experts=E,
                top_k=4,
                s_in=sin,
                s_mid=smid,
                codebooks_blob=cbs,
                expert_blobs=blobs,
                codec="trellis_l14",
            )
            f = V4LayerFile(p, direct=False)
            try:
                self.assertEqual(f.header.version, VERSION_TRELLIS)
                self.assertEqual(f.codec, "trellis_l14")
                for e in range(E):
                    raw = f.read_expert_raw(e)
                    t1, p1_exp, sc1_exp = expected_fc1[e]
                    p1_got, x1, x2, sc1_got, nxt = deserialize_matrix_payload(
                        raw, 0, 2 * I, H, t1, group_size=0, scale_bytes=2, codec="trellis_l14"
                    )
                    self.assertIsNone(x1)
                    self.assertIsNone(x2)
                    self.assertTrue(np.array_equal(p1_got, p1_exp))
                    self.assertTrue(np.array_equal(sc1_got, sc1_exp))
                    self.assertEqual(TRELLIS_TIER_SPECS[t1]["b_step"], 4 + t1)
                    # Unpack SOA on CPU produces finite [2*I, H] tensor
                    w_unp = unpack_trellis_l14_soa_ref(
                        torch.from_numpy(p1_got.copy()), g_f32, t1, torch.from_numpy(sc1_got.copy())
                    )
                    self.assertEqual(tuple(w_unp.shape), (2 * I, H))
                    self.assertTrue(torch.isfinite(w_unp).all().item())
            finally:
                f.close()


if __name__ == "__main__":
    unittest.main()
