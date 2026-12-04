"""Unit tests for Lex4 presets, KV budget calculation, and CLI docker command generation."""
from __future__ import annotations

from pathlib import Path
import unittest

from lex4.cli import build_docker_run_cmd, main as cli_main
from lex4.presets import (
    DEFAULT_DRAFTER_REPO,
    GIB,
    PRESETS,
    compute_kv_gib_for_context,
    resolve_preset,
)


class TestPresetsAndCli(unittest.TestCase):
    def test_builtin_presets(self) -> None:
        self.assertIn("balanced", PRESETS)
        self.assertIn("low-ram", PRESETS)
        self.assertIn("max-quality", PRESETS)

        bal = resolve_preset("balanced")
        self.assertEqual(bal.cache_budget_gb, 83.0)
        self.assertEqual(bal.kv_cache_gib, 8.0)
        self.assertEqual(bal.max_model_len, 262144)
        self.assertEqual(bal.kv_cache_bytes, 8 * GIB)
        self.assertTrue(bal.recommended)

        low = resolve_preset("64gb")
        self.assertEqual(low.name, "low-ram")
        self.assertEqual(low.cache_budget_gb, 64.0)
        self.assertEqual(low.max_model_len, 262144)

        mq = resolve_preset("86gb")
        self.assertEqual(mq.name, "max-quality")
        self.assertEqual(mq.cache_budget_gb, 86.0)
        self.assertEqual(mq.kv_cache_gib, 4.0)
        self.assertEqual(mq.max_model_len, 102400)

    def test_custom_overrides_and_guards(self) -> None:
        p = resolve_preset("balanced", ram_gb=76, context=131072, default_mode="ultra")
        self.assertEqual(p.name, "balanced-custom")
        self.assertEqual(p.cache_budget_gb, 76.0)
        self.assertEqual(p.kv_cache_gib, 4.0)
        self.assertEqual(p.default_mode, "exact")

        self.assertEqual(compute_kv_gib_for_context(65536), 4.0)
        self.assertEqual(compute_kv_gib_for_context(262144), 8.0)
        self.assertGreater(compute_kv_gib_for_context(393216), 8.0)

        with self.assertRaises(ValueError):
            resolve_preset("balanced", ram_gb=92, context=262144)  # 92 + 8 > 96 ceiling
        with self.assertRaises(ValueError):
            resolve_preset("nonexistent")
        with self.assertRaises(ValueError):
            resolve_preset("balanced", default_mode="bogus")

    def test_build_docker_cmd_drafter_and_no_drafter(self) -> None:
        bal = resolve_preset("balanced")
        cmd = build_docker_run_cmd(bal, model_dir=Path("/tmp/fake-model"))
        joined = " ".join(cmd)
        self.assertIn("LEX4_CACHE_BUDGET_GB=83", joined)
        self.assertIn("LEX4_MAX_MODEL_LEN=262144", joined)
        self.assertIn(f"LEX4_DRAFTER={DEFAULT_DRAFTER_REPO}", joined)
        self.assertIn("LEX4_AUTO_MODE=true", joined)
        self.assertIn("--restart unless-stopped", joined)

        cmd_clean = build_docker_run_cmd(bal, model_dir=Path("/tmp/fake-model"), drafter=None, auto_mode=False)
        joined_clean = " ".join(cmd_clean)
        self.assertIn("LEX4_DRAFTER=none", joined_clean)
        self.assertIn("LEX4_AUTO_MODE=false", joined_clean)

    def test_cli_presets_and_dry_run(self) -> None:
        self.assertEqual(cli_main(["presets"]), 0)
        self.assertEqual(cli_main(["up", "--preset", "low-ram", "--no-drafter", "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
