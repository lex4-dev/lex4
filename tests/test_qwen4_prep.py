"""Unit tests for Qwen4-35B-A3B preparation (3D fused MoE, MTP guards, BF16 KL, export).

Pure-stdlib + NumPy tests run cleanly on any host (including macOS without PyTorch).
PyTorch / safetensors round-trip tests run automatically when installed (CI & DGX Spark).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import safetensors.torch as st_torch
    HAS_SAFETENSORS = True
except ImportError:
    st_torch = None  # type: ignore[assignment]
    HAS_SAFETENSORS = False

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, str(REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


QWEN4_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "dtype": "bfloat16",
        "hidden_act": "silu",
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "vocab_size": 248320,
        "max_position_embeddings": 1048576,
        "mtp_num_hidden_layers": 1,
        "tie_word_embeddings": False,
    },
}


class TestQwen4PurePythonPrep(unittest.TestCase):
    def test_trunk_layer_regex_excludes_mtp_everywhere(self):
        exp = _load_module("qwen4_export_checkpoint", "scripts/qwen4_export_checkpoint.py")
        cap = _load_module("qwen4_capture_calib", "scripts/qwen4_capture_calib.py")

        encoded = set(range(40))
        # Must match trunk routed experts
        self.assertTrue(exp.is_trunk_moe_expert_key("model.language_model.layers.0.mlp.experts.gate_up_proj", encoded))
        self.assertTrue(exp.is_trunk_moe_expert_key("model.language_model.layers.39.mlp.experts.down_proj", encoded))
        self.assertTrue(exp.is_trunk_moe_expert_key("model.layers.12.mlp.experts.5.gate_proj.weight", encoded))

        # Must NEVER match MTP, shared_expert, router gate, PLE, or vision!
        for keep_key in (
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.down_proj",
            "model.mtp.layers.0.mlp.experts.gate_up_proj",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.2.ple_embed.weight",
            "model.visual.blocks.0.mlp.linear_fc1.weight",
            "lm_head.weight",
        ):
            self.assertFalse(exp.is_trunk_moe_expert_key(keep_key, encoded), f"Should keep {keep_key}")

        # Capture hook trunk-layer extractor
        self.assertEqual(cap._extract_trunk_layer("language_model.model.layers.0.mlp.gate"), 0)
        self.assertEqual(cap._extract_trunk_layer("model.layers.39.mlp.gate"), 39)
        self.assertIsNone(cap._extract_trunk_layer("mtp.layers.0.mlp.gate"))
        self.assertIsNone(cap._extract_trunk_layer("model.mtp.layers.0.mlp.gate"))

    def test_overlay_and_release_dry_run_shard_classification(self):
        exp = _load_module("qwen4_export_checkpoint", "scripts/qwen4_export_checkpoint.py")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "bf16"
            l4 = Path(tmp) / "lex4"
            ov = Path(tmp) / "overlay"
            rel = Path(tmp) / "release"
            src.mkdir()
            l4.mkdir()

            (src / "config.json").write_text(json.dumps(QWEN4_CONFIG))
            (src / "model-00001-of-00003.safetensors").write_bytes(b"pure_moe")
            (src / "model-00002-of-00003.safetensors").write_bytes(b"mixed")
            (src / "model-00003-of-00003.safetensors").write_bytes(b"pure_non_moe")
            idx = {
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00003.safetensors",
                    "model.language_model.layers.0.mlp.experts.down_proj": "model-00002-of-00003.safetensors",
                    "model.language_model.layers.0.mlp.gate.weight": "model-00002-of-00003.safetensors",
                    "mtp.layers.0.mlp.experts.gate_up_proj": "model-00003-of-00003.safetensors",
                    "lm_head.weight": "model-00003-of-00003.safetensors",
                }
            }
            (src / "model.safetensors.index.json").write_text(json.dumps(idx))

            (l4 / "lex4-manifest.json").write_text(json.dumps({"layers": {"0": {"file": "lex4-layer-00000.lex4"}}}))
            (l4 / "lex4-layer-00000.lex4").write_bytes(b"LEX4")

            # Overlay mode: symlinks everything with 0 copy
            exp.export_overlay(src, l4, ov)
            self.assertTrue((ov / "lex4-manifest.json").is_symlink())
            self.assertTrue((ov / "lex4-layer-00000.lex4").is_symlink())
            self.assertTrue((ov / "config.json").is_symlink())
            self.assertTrue((ov / "model-00001-of-00003.safetensors").is_symlink())

            # Release dry-run: 1 pure MoE skipped, 1 mixed rewritten, 1 pure non-MoE linked (preserving MTP!)
            plan = exp.export_release(src, l4, rel, dry_run=True)
            self.assertEqual(plan["pure_moe_shards_skipped"], 1)
            self.assertEqual(plan["mixed_shards_rewritten"], 1)
            self.assertEqual(plan["pure_non_moe_shards_linked"], 1)
            self.assertEqual(plan["dropped_keys"], 2)
            self.assertEqual(plan["kept_keys"], 3)

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_exact_fp64_kl_math_and_streaming_invariance(self):
        ev = _load_module("eval_kl_bf16", "benchmarks/eval_kl_bf16.py")

        # 1) Exact analytical 2-class check: p = [0.7, 0.3], q = [0.4, 0.6]
        ref = np.log(np.array([[0.7, 0.3], [0.7, 0.3]], dtype=np.float64))
        cand = np.log(np.array([[0.4, 0.6], [0.4, 0.6]], dtype=np.float64))
        tgt = np.array([0, 1], dtype=np.int64)

        acc = ev.compute_exact_kl_chunk_np(ref, cand, tgt)
        s = acc.summary()
        expected_fwd = 0.7 * math.log(0.7 / 0.4) + 0.3 * math.log(0.3 / 0.6)
        expected_rev = 0.4 * math.log(0.4 / 0.7) + 0.6 * math.log(0.6 / 0.3)
        self.assertAlmostEqual(s["kl_nat"], expected_fwd, places=6)
        self.assertAlmostEqual(s["rev_kl_nat"], expected_rev, places=6)
        self.assertEqual(s["top1_pct"], 0.0)
        self.assertEqual(s["top5_pct"], 100.0)

        # 2) Identical logits + arbitrary row offset shift -> exact 0 KL & 100% Top-1
        rng = np.random.default_rng(42)
        logits = rng.standard_normal((32, 64)).astype(np.float64)
        t2 = rng.integers(0, 64, size=(32,), dtype=np.int64)
        shifted = logits + rng.uniform(-500.0, 500.0, size=(32, 1))
        acc0 = ev.compute_exact_kl_chunk_np(logits, shifted, t2)
        s0 = acc0.summary()
        self.assertAlmostEqual(s0["kl_nat"], 0.0, places=6)
        self.assertAlmostEqual(s0["rev_kl_nat"], 0.0, places=6)
        self.assertEqual(s0["top1_pct"], 100.0)
        self.assertAlmostEqual(s0["delta_ppl_pct"], 0.0, places=4)

        # 3) Streaming accumulation across micro-batches matches single-shot exact computation
        cand2 = logits + 0.1 * rng.standard_normal((32, 64)).astype(np.float32)
        full = ev.compute_exact_kl_chunk_np(logits, cand2, t2).summary()
        streamed = ev.KLAccumulator()
        for off in range(0, 32, 7):
            streamed.update(ev.compute_exact_kl_chunk_np(logits[off:off + 7], cand2[off:off + 7], t2[off:off + 7]))
        self.assertEqual(streamed.summary(), full)


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestQwen4TorchPrep(unittest.TestCase):
    def test_vllm_plugin_helpers_and_mtp_exclusion(self):
        from lex4.engine.vllm_plugin import _extract_trunk_layer_index, _lex4_noop_weight_loader

        self.assertEqual(_extract_trunk_layer_index("model.layers.3.mlp.experts"), 3)
        self.assertEqual(_extract_trunk_layer_index("model.language_model.layers.0.mlp.experts"), 0)
        self.assertEqual(_extract_trunk_layer_index("language_model.model.layers.39.mlp.experts"), 39)
        self.assertIsNone(_extract_trunk_layer_index("mtp.layers.0.mlp.experts"))
        self.assertIsNone(_extract_trunk_layer_index("model.mtp.layers.0.mlp.experts"))
        self.assertIsNone(_extract_trunk_layer_index("lm_head"))

        self.assertTrue(getattr(_lex4_noop_weight_loader, "supports_moe_loading", False))
        self.assertIsNone(_lex4_noop_weight_loader(None, None))
        self.assertTrue(_lex4_noop_weight_loader(None, None, "gate_up_proj", "w1", 0, return_success=True))

    def test_qwen4_spec_uniform_allocation_and_down_shift_math(self):
        from lex4.engine.codebooks import make_hadamard_128
        from lex4.engine.encoder import (
            apply_rht128,
            compute_shifted_down_target_and_hessian,
            group_tokens_by_expert,
            make_uniform_allocation,
            parse_moe_model_spec,
        )

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "qwen4"
            wdir = Path(tmp) / "work"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps(QWEN4_CONFIG))

            spec = parse_moe_model_spec(mdir)
            self.assertEqual(spec.model_arch, "qwen4_moe_text")
            self.assertEqual((spec.hidden_size, spec.intermediate_size, spec.num_experts, spec.top_k), (2048, 512, 256, 8))
            self.assertEqual(spec.moe_layers, list(range(40)))
            self.assertEqual(spec.scoring_func, "softmax")
            self.assertTrue(spec.norm_topk_prob)

            alloc_p = make_uniform_allocation(mdir, wdir, tier=4, codec="trellis_l14")
            alloc = json.loads(alloc_p.read_text())
            self.assertEqual(alloc["real_code_bpw"], 4.0)
            self.assertAlmostEqual(alloc["scale_bpw"], 0.01563, places=4)
            self.assertAlmostEqual(alloc["est_moe_gb"], 16.17, delta=0.15)
            self.assertEqual(len(alloc["layers"]), 40)
            self.assertEqual(alloc["layers"]["0"]["tier_fc1"], [4] * 256)

        # Verify `compute_shifted_down_target_and_hessian` absorbs linear gain error from quantized gate_up!
        dev = torch.device("cpu")
        g = torch.Generator().manual_seed(123)
        H, I, E, N = 128, 128, 2, 1024
        x = torch.randn((N, H), generator=g, dtype=torch.bfloat16)
        wg = torch.randn((I, H), generator=g, dtype=torch.bfloat16) * 0.1
        wu = torch.randn((I, H), generator=g, dtype=torch.bfloat16) * 0.1
        wd = torch.randn((H, I), generator=g, dtype=torch.bfloat16) * 0.1
        # Simulate a systematic 1.08x gain error in quantized up_proj -> mid_q = 1.08 * mid_c
        wg_q = wg.clone()
        wu_q = (wu.float() * 1.08).to(torch.bfloat16)

        ids = np.zeros((N, 1), dtype=np.int32)
        wts = np.ones((N, 1), dtype=np.float32)
        s_t, s_w, bounds, _ = group_tokens_by_expert(ids, wts, E)
        dom_batches = [(x, s_t, s_w, bounds)]

        H128 = make_hadamard_128(dev, torch.float32)
        s_mid = torch.ones((I,), dtype=torch.float32)
        Wd_r = apply_rht128(wd, H128, s_mid)

        Wd_shift, _, _, _ = compute_shifted_down_target_and_hessian(
            dom_batches, 0, wg, wu, wg_q, wu_q, Wd_r, H128, s_mid, None, dev,
            base_damp=0.05, cold_damp=0.0, bos_clip_mult=10.0,
        )
        mid_c = torch.nn.functional.silu(torch.nn.functional.linear(x, wg).float()) * torch.nn.functional.linear(x, wu).float()
        mid_q = (torch.nn.functional.silu(torch.nn.functional.linear(x, wg_q).float()) * torch.nn.functional.linear(x, wu_q).float()).to(torch.bfloat16).float()
        mr_c = apply_rht128(mid_c, H128, s_mid)
        mr_q = apply_rht128(mid_q, H128, s_mid)
        y_ref = mr_c @ Wd_r.t()
        err_unshifted = (mr_q @ Wd_r.t() - y_ref).pow(2).mean().item()
        err_shifted = (mr_q @ Wd_shift.t() - y_ref).pow(2).mean().item()
        self.assertLess(err_shifted, err_unshifted * 0.15)

    @unittest.skipUnless(HAS_SAFETENSORS, "safetensors required")
    def test_universal_source_fused_3d_qwen4_and_mtp_exclusion(self):
        from lex4.engine.encoder import UniversalMoESource, parse_moe_model_spec

        E, H, I = 4, 128, 128
        cfg = json.loads(json.dumps(QWEN4_CONFIG))
        cfg["text_config"].update({"hidden_size": H, "moe_intermediate_size": I, "num_experts": E, "num_hidden_layers": 2})

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "qwen4_3d"
            mdir.mkdir()
            (mdir / "config.json").write_text(json.dumps(cfg))

            g_true = torch.randn((E, I, H), dtype=torch.bfloat16)
            u_true = torch.randn((E, I, H), dtype=torch.bfloat16)
            d_true = torch.randn((E, H, I), dtype=torch.bfloat16)
            gu_fused = torch.cat([g_true, u_true], dim=1).contiguous()  # [E, 2*I, H]

            # Deliberately put MTP layer 0 AFTER trunk layer 0 in the same index to test prefix safety!
            st_torch.save_file(
                {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": gu_fused,
                    "model.language_model.layers.0.mlp.experts.down_proj": d_true,
                },
                str(mdir / "shard_0.safetensors"),
            )
            st_torch.save_file(
                {
                    "model.language_model.layers.1.mlp.experts.gate_up_proj": gu_fused.transpose(1, 2).contiguous(),  # transposed [E, H, 2*I]
                    "model.language_model.layers.1.mlp.experts.down_proj": d_true,
                    "mtp.layers.0.mlp.experts.gate_up_proj": torch.zeros_like(gu_fused),
                    "mtp.layers.0.mlp.experts.down_proj": torch.zeros_like(d_true),
                },
                str(mdir / "shard_1.safetensors"),
            )
            idx = {
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": "shard_0.safetensors",
                    "model.language_model.layers.0.mlp.experts.down_proj": "shard_0.safetensors",
                    "model.language_model.layers.1.mlp.experts.gate_up_proj": "shard_1.safetensors",
                    "model.language_model.layers.1.mlp.experts.down_proj": "shard_1.safetensors",
                    "mtp.layers.0.mlp.experts.gate_up_proj": "shard_1.safetensors",
                    "mtp.layers.0.mlp.experts.down_proj": "shard_1.safetensors",
                }
            }
            (mdir / "model.safetensors.index.json").write_text(json.dumps(idx))

            spec = parse_moe_model_spec(mdir)
            src = UniversalMoESource(mdir, spec)
            self.assertEqual(src.layer_prefix, "model.language_model.layers.")
            self.assertEqual(len(src.layer_shards[0]), 1)  # Must NOT include shard_1's mtp.layers.0!

            g0, u0, d0 = src.load_layer_weights(0, torch.device("cpu"))
            self.assertTrue(torch.equal(g0, g_true))
            self.assertTrue(torch.equal(u0, u_true))
            self.assertTrue(torch.equal(d0, d_true))

            g1, u1, d1 = src.load_layer_weights(1, torch.device("cpu"))
            self.assertTrue(torch.equal(g1, g_true))
            self.assertTrue(torch.equal(u1, u_true))
            self.assertTrue(torch.equal(d1, d_true))

    def test_lex4_v2_trellis_container_qwen4_geometry_roundtrip(self):
        from lex4.engine.format import (
            BLOCK_ALIGN,
            VERSION_TRELLIS,
            V4LayerFile,
            expert_payload_bytes,
            write_v4_layer,
        )

        H, I, E = 2048, 512, 16
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "qwen4_l0.lex4")
            nb = expert_payload_bytes(H, I, 4, 4, group_size=0, scale_bytes=2, codec="trellis_l14")
            blobs = [(4, 4, bytes([(e * 17 + 3) & 0xFF]) * nb) for e in range(E)]
            g_lut = np.arange(256, dtype=np.uint8)
            cbs = {tid: (g_lut, 0.0125) for tid in range(5)}
            sin = np.ones(H, dtype=np.int8)
            smid = -np.ones(I, dtype=np.int8)

            info = write_v4_layer(
                p,
                model_arch="qwen4_moe_text",
                layer_index=0,
                hidden_size=H,
                intermediate_size=I,
                num_experts=E,
                top_k=8,
                s_in=sin,
                s_mid=smid,
                codebooks_blob=cbs,
                expert_blobs=blobs,
                codec="trellis_l14",
            )
            lf = V4LayerFile(p, direct=False)
            try:
                self.assertEqual(lf.header.version, VERSION_TRELLIS)
                self.assertEqual(lf.codec, "trellis_l14")
                self.assertEqual((lf.header.hidden_size, lf.header.intermediate_size, lf.header.num_experts), (H, I, E))
                self.assertEqual(lf.header.data_offset % BLOCK_ALIGN, 0)
                for e in range(E):
                    self.assertEqual(lf.header.experts[e]["offset"] % BLOCK_ALIGN, 0)
                    self.assertEqual(lf.read_expert_raw(e), blobs[e][2])
            finally:
                lf.close()


if __name__ == "__main__":
    unittest.main()
