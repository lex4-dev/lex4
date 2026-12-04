"""Unit tests for Lex4 Smart Proxy mode-dial routing, prefix overrides, and stats."""
from __future__ import annotations

import json
import unittest

from lex4.proxy import (
    classify_auto_lexicon_mode,
    normalize_lexicon_mode,
    prepare_chat_request,
)


class TestLex4Proxy(unittest.TestCase):
    def test_mode_normalization_and_api_keys(self) -> None:
        self.assertEqual(normalize_lexicon_mode("fast"), "fast")
        self.assertEqual(normalize_lexicon_mode("ULTRA"), "exact")
        self.assertEqual(normalize_lexicon_mode("lossless"), "exact")

        body = json.dumps({
            "model": "GLM-5.3-Flash",
            "lex4_mode": "exact",
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8")
        out_b, changed, meta = prepare_chat_request(
            "/v1/chat/completions", body, enable_auto_mode=True
        )
        self.assertTrue(changed)
        self.assertEqual(meta["lexicon_mode"], "exact")
        self.assertEqual(meta["mode_source"], "api")
        parsed = json.loads(out_b.decode("utf-8"))
        self.assertNotIn("lex4_mode", parsed)
        self.assertEqual(parsed["vllm_xargs"]["lexicon_mode"], "exact")

    def test_legacy_lexicon_mode_still_supported(self) -> None:
        body = json.dumps({
            "model": "GLM-5.3-Flash",
            "lexicon_mode": "fast",
            "messages": [{"role": "user", "content": "Write a Python binary search"}],
        }).encode("utf-8")
        _, _, meta = prepare_chat_request("/v1/chat/completions", body, enable_auto_mode=True)
        self.assertEqual(meta["lexicon_mode"], "fast")
        self.assertEqual(meta["mode_source"], "api")

    def test_prefix_commands_override_auto(self) -> None:
        for prefix, expected_mode in (("/fast", "fast"), ("/balanced", "balanced"), ("/exact", "exact"), ("/ultra", "exact")):
            body = json.dumps({
                "model": "GLM-5.3-Flash",
                "messages": [{"role": "user", "content": f"{prefix} Compute 17 * 23"}],
            }).encode("utf-8")
            out_b, changed, meta = prepare_chat_request(
                "/v1/chat/completions", body, enable_auto_mode=True
            )
            self.assertTrue(changed)
            self.assertEqual(meta["lexicon_mode"], expected_mode)
            self.assertEqual(meta["mode_source"], "prefix")
            parsed = json.loads(out_b.decode("utf-8"))
            self.assertEqual(parsed["messages"][0]["content"], "Compute 17 * 23")

    def test_smart_auto_router(self) -> None:
        # Context compression (`enable_thinking: False`) -> fast
        m, r = classify_auto_lexicon_mode(
            {"messages": [{"role": "user", "content": "Summarize this conversation."}]},
            caller_effort=None,
            enable_thinking_false=True,
        )
        self.assertEqual((m, r), ("fast", "enable_thinking_false"))

        # Quick action log -> fast
        m, r = classify_auto_lexicon_mode(
            {"messages": [{"role": "user", "content": "log my weight 185.2 lbs"}]},
            caller_effort="low",
            enable_thinking_false=False,
        )
        self.assertEqual((m, r), ("fast", "quick_action"))

        # Coding / math -> balanced
        m, r = classify_auto_lexicon_mode(
            {"messages": [{"role": "user", "content": "Write a Python function for binary search."}]},
            caller_effort="low",
            enable_thinking_false=False,
        )
        self.assertEqual((m, r), ("balanced", "complex_or_long"))

        # High effort -> balanced
        m, r = classify_auto_lexicon_mode(
            {"messages": [{"role": "user", "content": "hi"}]},
            caller_effort="high",
            enable_thinking_false=False,
        )
        self.assertEqual((m, r), ("balanced", "high_effort"))


if __name__ == "__main__":
    unittest.main()
