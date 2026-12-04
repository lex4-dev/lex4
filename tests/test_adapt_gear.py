"""Unit tests for lexicon.vllm_one.adapt_gear (2-gear fill-ratio adaptive speculative depth)."""
from __future__ import annotations

import unittest

from lex4 import adapt_gear as ag


class TestAdaptGear(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        self.assertFalse(ag.is_enabled({}))
        self.assertTrue(ag.is_enabled({"LEXICON_ADAPT_GEAR": "1"}))
        cfg = ag.read_config({})
        self.assertEqual(
            cfg,
            {
                "low": 2,
                "high": 7,
                "down_ratio": 0.28,
                "up_ratio": 0.64,
                "down_instant": 0.20,
                "up_instant": 0.64,
                "confirm_down": 2,
                "confirm_up": 1,
            },
        )
        self.assertEqual(ag.active_query_lens({}), {3, 8})
        with self.assertRaises(ValueError):
            ag.read_config({"LEXICON_ADAPT_LOW": "0"})
        with self.assertRaises(ValueError):
            ag.read_config({"LEXICON_ADAPT_LOW": "7", "LEXICON_ADAPT_HIGH": "7"})
        with self.assertRaises(ValueError):
            ag.read_config({"LEXICON_ADAPT_DOWN_RATIO": "0.60", "LEXICON_ADAPT_UP_RATIO": "0.50"})

    def test_realistic_workload_transitions(self):
        kw = dict(low=2, high=7, down_ratio=0.30, up_ratio=0.64)
        # High gear (d=7): coding (2.85/7 = 40.7%), tools (4.15/7 = 59.3%), edits (6.4/7 = 91.4%) stay at d=7
        self.assertEqual(ag.next_gear(7, 2.85, 7.0, **kw)[0], 7)
        self.assertEqual(ag.next_gear(7, 4.15, 7.0, **kw)[0], 7)
        self.assertEqual(ag.next_gear(7, 6.40, 7.0, **kw)[0], 7)
        # High gear (d=7): chat T=1.0 (1.43/7 = 20.4%) and chat T=0.6 (1.71/7 = 24.4%) shift DOWN to d=2
        self.assertEqual(ag.next_gear(7, 1.43, 7.0, **kw)[0], 2)
        self.assertEqual(ag.next_gear(7, 1.71, 7.0, **kw)[0], 2)
        # Low gear (d=2): chat T=1.0 (1.13/2 = 56.5%) and chat T=0.6 (1.19/2 = 59.5%) stay at d=2
        self.assertEqual(ag.next_gear(2, 1.13, 2.0, **kw)[0], 2)
        self.assertEqual(ag.next_gear(2, 1.19, 2.0, **kw)[0], 2)
        # Low gear (d=2): coding (1.43/2 = 71.5%), tools (1.81/2 = 90.5%), edits (1.93/2 = 96.5%) jump UP to d=7
        self.assertEqual(ag.next_gear(2, 1.43, 2.0, **kw)[0], 7)
        self.assertEqual(ag.next_gear(2, 1.81, 2.0, **kw)[0], 7)
        self.assertEqual(ag.next_gear(2, 1.93, 2.0, **kw)[0], 7)

    def test_hysteresis_eliminates_noise_pingpong(self):
        kw = dict(low=2, high=7, down_ratio=0.28, up_ratio=0.64, down_instant=0.20, up_instant=0.64, confirm_down=2, confirm_up=1)
        # Single borderline coding dip at d=7 (1.8/7 = 25.7%) holds high gear with streak=1
        d, _, st = ag.next_gear_hysteresis(7, 1.8, 7.0, 0, **kw)
        self.assertEqual((d, st), (7, 1))
        # Recovery window resets streak
        d, _, st = ag.next_gear_hysteresis(7, 2.5, 7.0, st, **kw)
        self.assertEqual((d, st), (7, 0))
        # Two consecutive borderline dips drop to d=2
        d, _, st = ag.next_gear_hysteresis(7, 1.8, 7.0, 0, **kw)
        self.assertEqual((d, st), (7, 1))
        d, _, st = ag.next_gear_hysteresis(7, 1.8, 7.0, st, **kw)
        self.assertEqual((d, st), (2, 0))
        # Clear chat window (1.3/7 = 18.6% < 20%) snaps down immediately
        d, _, st = ag.next_gear_hysteresis(7, 1.3, 7.0, 0, **kw)
        self.assertEqual((d, st), (2, 0))
        # Fast coding/tools recovery at d=2 (1.4/2 = 70% >= 64%) snaps UP on window #1
        d, _, st = ag.next_gear_hysteresis(2, 1.4, 2.0, 0, **kw)
        self.assertEqual((d, st), (7, 0))

    def test_vllm_controller_patch_if_available(self):
        try:
            from vllm.v1.spec_decode.dynamic.acceptance_length import AcceptanceLengthController
        except Exception:
            self.skipTest("vllm not installed on this host")

        orig = AcceptanceLengthController.observe_batch
        old_state = dict(ag.STATE)
        try:
            ag.STATE["patched"] = False
            ag.reset_stats()
            self.assertTrue(ag.patch({"LEXICON_ADAPT_GEAR": "1"}))
            ctrl = AcceptanceLengthController(max_num_spec_tokens=7, observation_window=4)
            # 1) Coding window at d=7 -> stays at 7
            upd = None
            for _ in range(4):
                upd = ctrl.observe_batch(num_drafts=1, num_draft_tokens=7, num_accepted_tokens=3)
            self.assertIsNotNone(upd)
            self.assertEqual(upd.num_spec_tokens, 7)
            # 2) Chat window at d=7 (1/7 = 14.3% < 30%) -> drops to 2
            for _ in range(4):
                upd = ctrl.observe_batch(num_drafts=1, num_draft_tokens=7, num_accepted_tokens=1)
            self.assertEqual(upd.previous_num_spec_tokens, 7)
            self.assertEqual(upd.num_spec_tokens, 2)
            # 3) Chat window at d=2 (1/2 = 50% < 64%) -> stays at 2
            for _ in range(4):
                upd = ctrl.observe_batch(num_drafts=1, num_draft_tokens=2, num_accepted_tokens=1)
            self.assertEqual(upd.num_spec_tokens, 2)
            # 4) Coding/tools recovery at d=2 (2/2 = 100% >= 64%) -> snaps back to 7
            for _ in range(4):
                upd = ctrl.observe_batch(num_drafts=1, num_draft_tokens=2, num_accepted_tokens=2)
            self.assertEqual(upd.previous_num_spec_tokens, 2)
            self.assertEqual(upd.num_spec_tokens, 7)

            st = ag.stats()
            self.assertEqual(st["shifts_down"], 1)
            self.assertEqual(st["shifts_up"], 1)
            self.assertEqual(st["windows"], 4)
        finally:
            AcceptanceLengthController.observe_batch = orig
            ag.STATE.clear()
            ag.STATE.update(old_state)


if __name__ == "__main__":
    unittest.main()
