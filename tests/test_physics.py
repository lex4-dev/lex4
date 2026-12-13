"""Unit tests for Lex4's zero-dependency physics planner and <5 ms performance estimator."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from lex4.cli import main as cli_main
from lex4.physics import (
    GPU_CATALOG,
    apply_auto_plan_to_env,
    derive_execution_plan,
    estimate_performance,
    plan_decode_split_k,
    plan_qsa_fp8_prefill_tile,
    recommend_dflash_schedule,
    resolve_gpu_spec,
    resolve_model_spec,
)


class TestHardwarePhysics(unittest.TestCase):
    def test_gb10_zero_env_plan_matches_verified_mma_v16_exact(self) -> None:
        gb10 = resolve_gpu_spec("gb10")
        plan = derive_execution_plan(gb10, paged=False)
        env = plan.to_env_defaults()

        # Exact verified 93.5 SparkModelBench mma_v16 settings on GB10
        self.assertEqual(env["LEX4_PREFILL_CHUNK"], "8192")
        self.assertEqual(env["LEX4_V3_PREFILL_FP8"], "1")
        self.assertEqual(env["LEX4_V3_PREFILL_V45"], "1")
        self.assertEqual(env["LEX4_V3_PREFILL_RED_BF16"], "1")
        self.assertEqual(env["LEX4_V3_V45_MIN_T"], "1024")
        self.assertEqual(env["LEX4_W8A16_DENSE"], "1")
        self.assertEqual(env["LEX4_W8A16_HC"], "1")
        self.assertEqual(env["LEX4_W8A16_SHARED_EXPERT"], "1")
        self.assertEqual(env["LEX4_FP8_PREFILL_DENSE"], "0")
        self.assertEqual(env["LEX4_FP8_DRAFT"], "0")
        self.assertEqual(env["LEX4_FP8_LMHEAD"], "0")
        self.assertEqual(env["LEX4_PREFILL_DENSE_FP8"], "1")
        self.assertEqual(env["LEX4_PREFILL_HC_FP8"], "0")
        self.assertEqual(env["LEX4_PREFILL_HC_BF16"], "1")
        self.assertEqual(env["LEX4_W8A16_GEMV_MAX_M"], "8")
        self.assertEqual(env["LEX4_INT8_MM_MAX_M"], "64")
        self.assertEqual(env["LEX4_FP8_GEMV_MAX_M"], "8")
        self.assertEqual(env["LEX4_FP8_PAD64"], "1")
        self.assertEqual(env["LEX4_SM121_HC_FUSED"], "1")
        self.assertEqual(env["LEX4_SM121_HC_I8"], "1")
        self.assertEqual(env["LEX4_SM121_HC_CUTEDSL"], "1")
        self.assertEqual(env["LEX4_SM121_QSA_TUNED"], "1")
        self.assertEqual(env["LEX4_SM121_QSA_FP8"], "1")
        self.assertEqual(env["LEX4_DFLASH_HOT_VOCAB"], "49152")
        self.assertEqual(env["LEX4_ADAPT_GEAR"], "1")
        self.assertEqual(env["LEX4_ADAPT_WINDOW"], "12")
        self.assertEqual(env["LEX4_ADAPT_DOWN_RATIO"], "0.14")
        self.assertEqual(env["LEX4_ADAPT_DOWN_INSTANT"], "0.10")
        self.assertEqual(env["LEX4_ADAPT_CONFIRM_DOWN"], "2")
        self.assertEqual(env["LEX4_ADAPT_UP_RATIO"], "0.72")
        self.assertEqual(env["LEX4_ADAPT_UP_INSTANT"], "0.78")
        self.assertEqual(plan.qsa_fp8_prefill_tile, (16, 1, 2, 3, True, False))

    def test_explicit_env_overrides_and_opt_out(self) -> None:
        gb10 = resolve_gpu_spec("gb10")
        env = {
            "LEX4_W8A16_GEMV_MAX_M": "16",
            "LEXICON_V4_PREFILL_CHUNK": "4096",
            "LEXICON_ADAPT_DOWN_RATIO": "0.28",
        }
        plan = apply_auto_plan_to_env(env, spec=gb10, paged=False)
        self.assertIsNotNone(plan)
        # Explicit LEX4_* and legacy LEXICON_* overrides must never be overwritten
        self.assertEqual(env["LEX4_W8A16_GEMV_MAX_M"], "16")
        self.assertNotIn("LEX4_PREFILL_CHUNK", env)
        self.assertNotIn("LEX4_ADAPT_DOWN_RATIO", env)
        # Unset knobs are populated automatically
        self.assertEqual(env["LEX4_V3_PREFILL_V45"], "1")
        self.assertEqual(env["LEX4_SM121_QSA_FP8"], "1")

        # Opt-out cleanly leaves environ untouched
        disabled_env = {"LEX4_AUTO_PLAN": "0"}
        self.assertIsNone(apply_auto_plan_to_env(disabled_env, spec=gb10))
        self.assertEqual(disabled_env, {"LEX4_AUTO_PLAN": "0"})

    def test_paged_vs_resident_auto_plan(self) -> None:
        gb10 = resolve_gpu_spec("gb10")
        paged_env = {"LEX4_CACHE_BUDGET_GB": "83"}
        plan = apply_auto_plan_to_env(paged_env, spec=gb10)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(plan.paged)
        self.assertEqual(paged_env["LEX4_PREFILL_CHUNK"], "512")
        self.assertEqual(paged_env["LEX4_W8A16_DENSE"], "0")
        self.assertNotIn("LEX4_ADAPT_GEAR", paged_env)

    def test_sm_saturation_split_k_and_smem_tiling_across_gpus(self) -> None:
        gb10 = resolve_gpu_spec("gb10")
        rtx5090 = resolve_gpu_spec("rtx5090")
        h100 = resolve_gpu_spec("h100")
        b200 = resolve_gpu_spec("b200")

        # GB10 (48 SMs): exact empirical optimum T<=12 (sk1=2) and T<=4 (sk2=2)
        for t in (1, 2, 3, 4):
            self.assertEqual(
                plan_decode_split_k(gb10, num_tokens=t, num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512),
                (2, 2),
            )
        for t in (5, 8, 12):
            self.assertEqual(
                plan_decode_split_k(gb10, num_tokens=t, num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512),
                (2, 1),
            )
        for t in (13, 16, 32, 64):
            self.assertEqual(
                plan_decode_split_k(gb10, num_tokens=t, num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512),
                (1, 1),
            )

        # RTX 5090 (170 SMs): split-K automatically stays active at T=16 to keep all 170 SMs fed
        self.assertEqual(
            plan_decode_split_k(rtx5090, num_tokens=16, num_experts=256, top_k=8, hidden_size=2048, intermediate_size=512),
            (2, 2),
        )

        # SMEM-capacity QSA FP8 tiling
        self.assertEqual(plan_qsa_fp8_prefill_tile(gb10), (16, 1, 2, 3, True, False))
        self.assertEqual(plan_qsa_fp8_prefill_tile(rtx5090), (16, 1, 2, 3, True, False))
        self.assertEqual(plan_qsa_fp8_prefill_tile(h100), (64, 1, 4, 5, False, True))
        self.assertEqual(plan_qsa_fp8_prefill_tile(b200), (64, 1, 4, 5, False, True))

        # SM89/SM90/SM100/SM120/SM121 all support native mma.m16n8k32.e4m3 cooperative v45 prefill;
        # SM80 (A100) / SM86 (RTX 3090) cleanly fall back to exact BF16 MMA.
        a100_plan = derive_execution_plan(resolve_gpu_spec("a100"))
        self.assertFalse(a100_plan.v3_prefill_fp8)
        self.assertFalse(a100_plan.v3_prefill_red_bf16)

        rtx4090_plan = derive_execution_plan(resolve_gpu_spec("rtx4090"))
        self.assertTrue(rtx4090_plan.v3_prefill_fp8)
        self.assertTrue(rtx4090_plan.v3_prefill_v45)
        self.assertFalse(rtx4090_plan.v3_prefill_red_bf16)

        h100_plan = derive_execution_plan(h100)
        self.assertTrue(h100_plan.v3_prefill_fp8)
        self.assertTrue(h100_plan.v3_prefill_red_bf16)
        self.assertFalse(h100_plan.fp8_pad64)
        self.assertEqual(h100_plan.int8_mm_max_m, 32)
        b200_plan = derive_execution_plan(b200)
        self.assertTrue(b200_plan.v3_prefill_fp8)
        self.assertTrue(b200_plan.v3_prefill_red_bf16)

    def test_fast_estimator_gb10_calibration_and_local_config(self) -> None:
        gb10 = resolve_gpu_spec("gb10")
        qwen4 = resolve_model_spec("qwen4-35b-a3b")
        est = estimate_performance(qwen4, gb10)

        # Must run in well under 5 ms
        self.assertLess(est["estimate_ms"], 5.0)
        # Calibrated within tight bounds of verified 93.5 mma_v16 SparkModelBench run
        self.assertTrue(est["memory"]["fits_resident"])
        self.assertAlmostEqual(est["memory"]["kv_budget_gib"], 35.5, delta=3.0)
        self.assertAlmostEqual(est["throughput"]["prefill_cold_tok_s"]["32768"], 7088.0, delta=450.0)
        self.assertAlmostEqual(est["throughput"]["prefill_cold_tok_s"]["262144"], 6428.0, delta=450.0)
        self.assertAlmostEqual(est["throughput"]["decode_prose_tok_s"], 91.3, delta=10.0)
        self.assertAlmostEqual(est["throughput"]["decode_code_tok_s"], 159.0, delta=18.0)
        self.assertAlmostEqual(est["throughput"]["decode_structured_tok_s"], 277.4, delta=20.0)
        self.assertAlmostEqual(est["throughput"]["concurrency"]["8"]["aggregate_tok_s"], 406.1, delta=35.0)

        # Recommended DFlash2 schedule includes B=1 d=7 and B=9..12 d=2 (FULL graph coverage)
        sched = recommend_dflash_schedule(gb10, qwen4)
        self.assertEqual(sched[0], [1, 1, 7])
        self.assertIn([9, 12, 2], sched)

        # Local directory with config.json + lex4-manifest.json works offline
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(
                json.dumps(
                    {
                        "num_hidden_layers": 32,
                        "num_experts": 128,
                        "num_experts_per_tok": 8,
                        "hidden_size": 2048,
                        "moe_intermediate_size": 512,
                        "vocab_size": 151936,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "max_position_embeddings": 131072,
                    }
                )
            )
            (d / "lex4-manifest.json").write_text(
                json.dumps(
                    {
                        "codec": "trellis_l14_v3",
                        "mean_bpw": 4.0,
                        "num_experts": 128,
                        "top_k": 8,
                        "hidden_size": 2048,
                        "intermediate_size": 512,
                        "total_bytes": int(6.5e9),
                        "layers": list(range(32)),
                    }
                )
            )
            local_m = resolve_model_spec(str(d))
            self.assertEqual(local_m.num_moe_layers, 32)
            self.assertAlmostEqual(local_m.moe_bytes_gb, 6.5, delta=0.1)
            local_est = estimate_performance(local_m, resolve_gpu_spec("rtx5090"))
            self.assertTrue(local_est["memory"]["fits_resident"])
            self.assertGreater(local_est["throughput"]["decode_code_tok_s"], 200.0)

    def test_cli_estimate_modes(self) -> None:
        self.assertEqual(cli_main(["estimate", "qwen4-35b-a3b", "--gpu", "gb10"]), 0)
        self.assertEqual(cli_main(["estimate", "qwen4-35b-a3b", "--all-gpus"]), 0)
        self.assertEqual(cli_main(["estimate", "glm-5.3-flash", "--gpu", "gb10", "--json"]), 0)
        self.assertGreaterEqual(len(GPU_CATALOG), 9)

    def test_cuda_kernels_modular_source_and_arch_resolver(self) -> None:
        from lex4.engine.cuda_kernels import EXPORTED_FUNCTIONS, assemble_cuda_source, resolve_cuda_arch

        src = assemble_cuda_source()
        self.assertIn("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", src)
        self.assertIn("lex4_mma_m16n8k32_fp8_emul", src)
        self.assertIn("v45_trellis_v3_fp8_mma_128_kernel", src)
        self.assertIn("v44_trellis_v3_unique_decode_gemm", src)
        self.assertIn("v45_hc_up_gate_mix_i8_kernel", src)
        self.assertIn("v46_pack_decode_groups_freeride_kernel", src)
        self.assertIn("v46_trellis_v3_dequant_bf16_kernel", src)
        self.assertIn("v46_hc_combine_norm_fp8_h2048_kernel", src)
        self.assertIn("v46_w8a8_gemv_dp4a_kernel", src)
        self.assertIn("v46_w4a8_gemv_dp4a_kernel", src)
        self.assertIn("v46_qsa_build_group_union_kernel", src)
        self.assertIn("v47_lmhead_2stage_exact", src)
        self.assertEqual(len(EXPORTED_FUNCTIONS), 39)

        import os

        saved_env = {
            k: os.environ.pop(k, None)
            for k in ("LEX4_CUDA_ARCH", "LEXICON_CUDA_ARCH")
        }
        try:
            self.assertEqual(resolve_cuda_arch((8, 0)), "sm_80")
            self.assertEqual(resolve_cuda_arch((8, 6)), "sm_86")
            self.assertEqual(resolve_cuda_arch((8, 9)), "sm_89")
            self.assertEqual(resolve_cuda_arch((9, 0)), "sm_90a")
            self.assertEqual(resolve_cuda_arch((10, 0)), "sm_100a")
            self.assertEqual(resolve_cuda_arch((12, 0)), "sm_120a")
            self.assertEqual(resolve_cuda_arch((12, 1)), "sm_121a")
        finally:
            for k, v in saved_env.items():
                if v is not None:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
