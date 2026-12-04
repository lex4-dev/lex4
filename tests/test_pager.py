"""Unit tests for Lexicon v4.3 native zero-doorbell `.lex4` expert cache & slot allocator."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from lex4.engine.pager import V4TierSlotAllocator, compute_global_layer_budgets, compute_layer_cache_plan


class TestLexiconV4Pager(unittest.TestCase):
    def test_slot_allocator_50k_random_stress_and_conservation(self):
        rng = random.Random(2026)
        E = 288
        tier_fc1 = [rng.choice([2, 3, 4]) for _ in range(E)]
        tier_fc2 = [rng.choice([2, 3, 4]) for _ in range(E)]
        elens = [(4 + tier_fc1[e]) * 2 + (4 + tier_fc2[e]) for e in range(E)]
        prio = list(range(E))
        rng.shuffle(prio)

        pinned, nc1, nc2, preload = compute_layer_cache_plan(
            tier_fc1, tier_fc2, elens, prio, keep_fraction=0.62, pin_fraction_of_kept=0.78
        )
        alloc = V4TierSlotAllocator(tier_fc1, tier_fc2, pinned, nc1, nc2)

        # Boot preload must fit cleanly with zero evictions
        for e in preload:
            s1, s2, ev = alloc.allocate_for(e)
            self.assertEqual(ev, [])
            self.assertGreaterEqual(s1, alloc.n_pin_fc1[tier_fc1[e]])
            self.assertGreaterEqual(s2, alloc.n_pin_fc2[tier_fc2[e]])

        cold = [e for e in range(E) if e not in pinned]
        self.assertGreater(len(cold), 50)

        def assert_invariants():
            # 1. Every pinned expert stays permanently resident in its fixed slot
            for e in pinned:
                self.assertGreaterEqual(alloc.loc1[e], 0)
                self.assertLess(alloc.loc1[e], alloc.n_pin_fc1[tier_fc1[e]])
                self.assertGreaterEqual(alloc.loc2[e], 0)
                self.assertLess(alloc.loc2[e], alloc.n_pin_fc2[tier_fc2[e]])
                self.assertNotIn(e, alloc.lru)
            # 2. Every cold expert is EITHER both resident OR both evicted (never half-resident!)
            res_fc1 = [0] * 5
            res_fc2 = [0] * 5
            seen_s1 = [set() for _ in range(5)]
            seen_s2 = [set() for _ in range(5)]
            for e in cold:
                l1, l2 = alloc.loc1[e], alloc.loc2[e]
                self.assertEqual(l1 >= 0, l2 >= 0, f"Half-resident expert {e}: loc1={l1}, loc2={l2}")
                if l1 >= 0:
                    self.assertIn(e, alloc.lru)
                    self.assertEqual(alloc.lru[e], (l1, l2))
                    t1, t2 = tier_fc1[e], tier_fc2[e]
                    self.assertNotIn(l1, seen_s1[t1])
                    self.assertNotIn(l2, seen_s2[t2])
                    seen_s1[t1].add(l1)
                    seen_s2[t2].add(l2)
                    res_fc1[t1] += 1
                    res_fc2[t2] += 1
                else:
                    self.assertNotIn(e, alloc.lru)
            # 3. Strict slot conservation per tier
            for t in range(5):
                self.assertEqual(res_fc1[t] + len(alloc.free_fc1[t]), alloc.n_cache_fc1[t])
                self.assertEqual(res_fc2[t] + len(alloc.free_fc2[t]), alloc.n_cache_fc2[t])

        assert_invariants()
        for step in range(50_000):
            e = rng.choice(cold)
            s1, s2, evicted = alloc.allocate_for(e)
            self.assertEqual((alloc.loc1[e], alloc.loc2[e]), (s1, s2))
            for v in evicted:
                self.assertEqual((alloc.loc1[v], alloc.loc2[v]), (-1, -1))
                self.assertNotIn(v, pinned)
            if (step + 1) % 2500 == 0:
                assert_invariants()
        assert_invariants()
        self.assertGreater(alloc.evictions, 1000)

    def test_protected_prefill_chunk_never_evicts_active_experts(self):
        rng = random.Random(99)
        E = 64
        tier_fc1 = [rng.choice([2, 3]) for _ in range(E)]
        tier_fc2 = [rng.choice([2, 3]) for _ in range(E)]
        elens = [100] * E
        pinned, nc1, nc2, preload = compute_layer_cache_plan(
            tier_fc1, tier_fc2, elens, list(range(E)), keep_fraction=0.55, pin_fraction_of_kept=0.5
        )
        alloc = V4TierSlotAllocator(tier_fc1, tier_fc2, pinned, nc1, nc2)
        for e in preload:
            alloc.allocate_for(e)

        cold = [e for e in range(E) if e not in pinned]
        # Pick a batch of cold experts strictly within each tier's cache capacity
        chunk = []
        c1 = [0] * 5
        c2 = [0] * 5
        for e in reversed(cold):
            t1, t2 = tier_fc1[e], tier_fc2[e]
            if c1[t1] < alloc.n_cache_fc1[t1] and c2[t2] < alloc.n_cache_fc2[t2]:
                chunk.append(e)
                c1[t1] += 1
                c2[t2] += 1
        prot = set(chunk)
        for e in chunk:
            alloc.allocate_for(e, protected=prot)
        # EVERY expert in `chunk` MUST remain resident simultaneously!
        for e in chunk:
            self.assertTrue(alloc.is_resident(e), f"Protected expert {e} was evicted!")

    def test_global_water_filling_layer_budgets(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Layer 0: flat uniform entropy (needs ~100%); Layer 1: very spiky (needs ~40%)
            flat = [1.0] * 64
            spiky = [20.0 if i < 16 else 0.1 for i in range(64)]
            (root / "expert_priority.json").write_text(json.dumps({"layers": {"0": flat, "1": spiky}}))
            manifest = {
                "layers": {
                    "0": {"total_bytes": int(50e9)},
                    "1": {"total_bytes": int(50e9)},
                }
            }
            b = compute_global_layer_budgets(root, manifest, budget_gb=70.0)
            self.assertGreater(b[0], b[1] + 0.30, f"Flat layer should get much higher budget: {b}")
            self.assertAlmostEqual(b[0], 1.0, places=3)
            tot_gb = (b[0] * 50.0) + (b[1] * 50.0)
            self.assertLessEqual(tot_gb, 70.5)
            self.assertGreaterEqual(tot_gb, 68.5)

    def test_decayed_weight_eviction_protects_hot_expert_against_outlier(self):
        import numpy as np

        # 4 cold experts all same tier, 2 cache slots (e0, e1 resident; e2, e3 cold)
        alloc = V4TierSlotAllocator(
            tier_fc1=[3, 3, 3, 3],
            tier_fc2=[3, 3, 3, 3],
            pinned_experts=set(),
            n_cache_fc1=[0, 0, 0, 2, 0],
            n_cache_fc2=[0, 0, 0, 2, 0],
            half_life=512.0,
        )
        alloc.allocate_for(0)
        alloc.allocate_for(1)
        # e0 gets heavy sustained traffic over 200 tokens; e1 only touched once recently (MRU in pure LRU!)
        mass_hot = np.array([180.0, 20.0, 0.0, 0.0], dtype=np.float64)
        alloc.decay_and_add_mass(mass_hot, 200.0)
        self.assertAlmostEqual(float(alloc.score.sum()), alloc.steady_sum, delta=1e-4)
        alloc.touch(1)  # e1 is now MRU, e0 is LRU — pure LRU would wrongly evict e0!
        _, _, evicted = alloc.allocate_for(2, boost_on_install=True)
        self.assertEqual(evicted, [1], f"Decayed-weight eviction should evict cold e1, not hot e0: {evicted}")
        self.assertTrue(alloc.is_resident(0))
        self.assertTrue(alloc.is_resident(2))
        # Admission grace floor: newly installed e2 must beat evicted e1's score, while remaining well below hot e0!
        self.assertGreater(float(alloc.score[2]), float(alloc.score[1]))
        self.assertLess(float(alloc.score[2]), float(alloc.score[0]))

    def test_rtaq_force_pin_conserves_budget(self):
        """Forcing RTAQ termination experts into pinned set must protect them with 0 extra slots."""
        from lex4.engine.pager import compute_layer_cache_plan

        E = 64
        t1 = [2] * E
        t2 = [3] * E
        elens = [1_000_000] * E
        prio = list(range(E))
        pin_base, c1_base, c2_base, _ = compute_layer_cache_plan(t1, t2, elens, prio, keep_fraction=0.60)
        # Pick 4 cold tail experts that were NOT pinned or even resident at boot
        rtaq = {55, 58, 61, 63}
        self.assertTrue(rtaq.isdisjoint(pin_base))
        pin_rtaq, c1_rtaq, c2_rtaq, _ = compute_layer_cache_plan(
            t1, t2, elens, prio, keep_fraction=0.60, force_pin_experts=rtaq
        )
        self.assertTrue(rtaq.issubset(pin_rtaq))
        self.assertEqual(len(pin_rtaq), len(pin_base))
        self.assertEqual(sum(c1_rtaq), sum(c1_base))
        self.assertEqual(sum(c2_rtaq), sum(c2_base))

    def test_long_prefill_resident_gate_prevents_nvme_thrashing(self):
        """Multi-chunk 42K prefill (21 x 2048t) must NOT self-thrash NVMe once resident mass >= target."""
        import numpy as np
        import torch
        from lex4.engine.pager import V4LayerPager, V4TierSlotAllocator

        E = 64
        t1 = [2] * E
        t2 = [2] * E
        # 42/64 experts (~65.6%) resident (10 pinned + 32 dynamic cache slots)
        alloc = V4TierSlotAllocator(
            t1, t2, pinned_experts=set(range(10)),
            n_cache_fc1=[0, 0, 32, 0, 0], n_cache_fc2=[0, 0, 32, 0, 0],
            half_life=512.0,
        )
        for e in range(10, 42):
            alloc.allocate_for(e)

        # Build a lightweight mock V4LayerPager (bypassing real fd/GPU transfers)
        lp = V4LayerPager.__new__(V4LayerPager)
        lp.E = E
        lp.alloc = alloc
        lp.miss_flags_np = np.zeros((E,), dtype=np.uint8)
        lp.prefill_sync_max = 3
        lp.prefill_long_min_tokens = 1024
        lp.prefill_long_sync_max = 4
        lp.prefill_long_hit_target = 0.72
        lp.prefill_max_decay_tokens = 256.0
        lp.prefill_async_max = 16
        lp.prefill_min_share = 0.010
        lp.prefill_long_min_share = 0.0060
        lp.prefill_async_min_share = 0.0020
        sync_loaded = []

        def _fake_load_wave_sync(wave):
            sync_loaded.extend(wave)
            for e in wave:
                alloc.allocate_for(e, protected=set(wave), boost_on_install=True)

        lp.load_wave_sync = _fake_load_wave_sync

        # Simulate a 21-chunk (42K token) domain switch: 78% mass on experts 0..41 + 22% on cold 42..51
        # Wait: make chunk 1 genuinely cold (only 55% resident -> loads <=4 heavy cold experts -> jumps >72%!)
        rng = np.random.default_rng(7)
        import torch
        for chunk in range(21):
            # Heavy domain experts are 36..55 (14 cold experts 42..55 + 6 resident 36..41) + background 0..35
            ids = np.empty((2048, 8), dtype=np.int64)
            ids[:, :4] = rng.integers(36, 52, size=(2048, 4))
            ids[:, 4:] = rng.integers(0, 36, size=(2048, 4))
            w = np.ones((2048, 8), dtype=np.float32) / 8.0
            lp.prepare_prefill_adaptive(torch.from_numpy(ids), torch.from_numpy(w))

        # Previously (PREFILL_LONG_SYNC_MAX=18, uncapped decay), 21 chunks did ~250-360 loads/layer!
        # With resident-mass gate + capped prefill decay, total sync loads across ALL 21 chunks must stay tiny!
        self.assertLessEqual(len(sync_loaded), 20, f"Too many sync loads across 21 chunks: {len(sync_loaded)}")
        self.assertAlmostEqual(float(alloc.score.sum()), alloc.steady_sum, delta=1e-3)

    def test_lexicon_mode_normalization_and_priority_union(self):
        from lex4.engine.pager import combine_lexicon_modes, normalize_lexicon_mode

        self.assertEqual(normalize_lexicon_mode("fast"), "fast")
        self.assertEqual(normalize_lexicon_mode("TURBO"), "fast")
        self.assertEqual(normalize_lexicon_mode("balanced"), "balanced")
        self.assertEqual(normalize_lexicon_mode("ultra"), "exact")
        self.assertEqual(normalize_lexicon_mode("EXACT"), "exact")
        self.assertEqual(normalize_lexicon_mode("unknown", default="fast"), "fast")
        self.assertEqual(combine_lexicon_modes(["fast", "fast"]), "fast")
        self.assertEqual(combine_lexicon_modes(["fast", "balanced"]), "balanced")
        self.assertEqual(combine_lexicon_modes(["fast", "exact"]), "exact")
        self.assertEqual(combine_lexicon_modes(["balanced", "ultra"]), "exact")
        self.assertEqual(combine_lexicon_modes([], default="balanced"), "balanced")

    def test_prepare_decode_exact_protects_step_residents_and_handles_tier_overflow(self):
        import numpy as np
        import torch
        from lex4.engine.pager import V4LayerPager, V4TierSlotAllocator

        E = 32
        t1 = [2] * E
        t2 = [2] * E
        # 4 pinned (0..3) + 8 cache slots (loaded 4..11) -> 12 resident, 20 cold
        alloc = V4TierSlotAllocator(
            t1, t2, pinned_experts=set(range(4)),
            n_cache_fc1=[0, 0, 8, 0, 0], n_cache_fc2=[0, 0, 8, 0, 0],
            half_life=512.0,
        )
        for e in range(4, 12):
            alloc.allocate_for(e)

        lp = V4LayerPager.__new__(V4LayerPager)
        lp.E = E
        lp.alloc = alloc
        lp.miss_flags_np = np.zeros((E,), dtype=np.uint8)
        lp.exact_decode_steps = 0
        lp.exact_decode_loads = 0
        lp._exact_decode_ready = False
        loads = []

        def _fake_load(wave, *, extra_protected=None, count_as="prefill"):
            prot = set(wave) | (set(extra_protected) if extra_protected else set())
            loads.append((list(wave), set(prot), count_as))
            for e in wave:
                alloc.allocate_for(e, protected=prot, boost_on_install=True)
                if count_as == "exact_decode":
                    lp.exact_decode_loads += 1
            return len(wave)

        lp.load_wave_sync = _fake_load

        # Case 1: Fits in 1 wave (2 pinned + 4 resident cold + 2 missing = 6 cold <= 8 cache slots)
        ids = torch.tensor([[0, 1, 4, 5, 6, 7, 12, 13]], dtype=torch.int32)
        w = torch.ones((1, 8), dtype=torch.float32) / 8.0
        ok = lp.prepare_decode_exact(ids, w)
        self.assertTrue(ok)
        self.assertTrue(lp.consume_exact_decode_ready())
        self.assertFalse(lp.consume_exact_decode_ready())
        self.assertEqual(len(loads), 1)
        self.assertEqual(set(loads[0][0]), {12, 13})
        self.assertEqual(loads[0][2], "exact_decode")
        for e in [0, 1, 4, 5, 6, 7, 12, 13]:
            self.assertTrue(alloc.is_resident(e), f"Expert {e} must be resident after prepare_decode_exact!")

        # Case 2: All resident -> 0 loads!
        ok2 = lp.prepare_decode_exact(ids, w)
        self.assertTrue(ok2)
        self.assertEqual(len(loads), 1)

        # Case 3: Tier overflow (10 distinct non-pinned experts > 8 cache slots) -> returns False (no partial load!)
        ids_big = torch.tensor([[4, 5, 6, 7, 12, 13, 14, 15], [16, 17, 4, 5, 6, 7, 12, 13]], dtype=torch.int32)
        w_big = torch.ones((2, 8), dtype=torch.float32) / 8.0
        ok3 = lp.prepare_decode_exact(ids_big, w_big)
        self.assertFalse(ok3)
        self.assertFalse(lp.consume_exact_decode_ready())
        self.assertEqual(len(loads), 1)

    def test_fast_mode_prefill_does_zero_nvme_loads(self):
        import numpy as np
        import torch
        from lex4.engine.pager import V4LayerPager, V4TierSlotAllocator

        E = 32
        alloc = V4TierSlotAllocator(
            [2] * E, [2] * E, pinned_experts=set(range(8)),
            n_cache_fc1=[0, 0, 8, 0, 0], n_cache_fc2=[0, 0, 8, 0, 0],
        )
        for e in range(8, 16):
            alloc.allocate_for(e)
        lp = V4LayerPager.__new__(V4LayerPager)
        lp.E = E
        lp.alloc = alloc
        lp.miss_flags_np = np.zeros((E,), dtype=np.uint8)
        lp.prefill_sync_max = 3
        lp.prefill_long_min_tokens = 1024
        lp.prefill_long_sync_max = 4
        lp.prefill_long_hit_target = 0.72
        lp.prefill_max_decay_tokens = 256.0
        lp.prefill_async_max = 16
        lp.prefill_min_share = 0.010
        lp.prefill_long_min_share = 0.0060
        lp.prefill_async_min_share = 0.0020
        loaded = []
        lp.load_wave_sync = lambda wave, **kw: loaded.extend(wave)

        ids = torch.full((64, 4), 20, dtype=torch.int32)  # 100% cold expert 20
        w = torch.ones((64, 4), dtype=torch.float32) / 4.0
        n = lp.prepare_prefill_adaptive(ids, w, sync_cap_override=0, async_cap_override=0)
        self.assertEqual(n, 0)
        self.assertEqual(loaded, [])
        self.assertEqual(int((lp.miss_flags_np == 2).sum()), 0)

    def test_lexicon_proxy_mode_dial_and_prefix_commands(self):
        from lex4 import proxy as mod

        # /exact prefix -> vllm_xargs.lexicon_mode=exact, reasoning_effort=high, cap=0
        b1 = json.dumps({"model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": "/exact Prove sqrt(2) is irrational."}]}).encode()
        out1, ch1, meta1 = mod.prepare_chat_request("/v1/chat/completions", b1, default_max_thinking_tokens=512)
        self.assertTrue(ch1)
        p1 = json.loads(out1)
        self.assertEqual(p1["vllm_xargs"]["lexicon_mode"], "exact")
        self.assertEqual(p1["chat_template_kwargs"]["reasoning_effort"], "high")
        self.assertEqual(p1["messages"][-1]["content"], "Prove sqrt(2) is irrational.")
        self.assertEqual(meta1["max_thinking_tokens"], 0)
        self.assertEqual(meta1["lexicon_mode"], "exact")

        # /ultra alias -> exact
        b2 = json.dumps({"model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": "/ultra Solve x^3=2."}]}).encode()
        out2, _, meta2 = mod.prepare_chat_request("/v1/chat/completions", b2, default_max_thinking_tokens=512)
        p2 = json.loads(out2)
        self.assertEqual(p2["vllm_xargs"]["lexicon_mode"], "exact")
        self.assertEqual(meta2["lexicon_mode"], "exact")

        # /fast prefix -> fast + zero-think prefill
        b3 = json.dumps({"model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": "/fast Hi there"}]}).encode()
        out3, _, meta3 = mod.prepare_chat_request("/v1/chat/completions", b3, default_max_thinking_tokens=512)
        p3 = json.loads(out3)
        self.assertEqual(p3["vllm_xargs"]["lexicon_mode"], "fast")
        self.assertTrue(p3["continue_final_message"])
        self.assertEqual(meta3["max_thinking_tokens"], 0)

        # Top-level API `lexicon_mode` stripped & mapped into `vllm_xargs` preserving other xargs
        b4 = json.dumps({
            "model": "GLM-5.3-Flash",
            "lexicon_mode": "ultra",
            "vllm_xargs": {"trace_id": "t1"},
            "messages": [{"role": "user", "content": "Hello"}],
        }).encode()
        out4, _, meta4 = mod.prepare_chat_request("/v1/chat/completions", b4)
        p4 = json.loads(out4)
        self.assertNotIn("lexicon_mode", p4)
        self.assertEqual(p4["vllm_xargs"], {"trace_id": "t1", "lexicon_mode": "exact"})
        self.assertEqual(meta4["lexicon_mode"], "exact")

    def test_heavy_boost_on_install_never_overflows_scores(self):
        """Regression test: 10,000+ consecutive boost_on_install evictions must stay strictly finite."""
        import math
        import torch
        from lex4.engine.pager import V4LayerPager

        rng = random.Random(39)
        E = 128
        t1 = [rng.choice([2, 3, 4]) for _ in range(E)]
        t2 = [rng.choice([3, 4]) for _ in range(E)]
        pinned, nc1, nc2, preload = compute_layer_cache_plan(
            t1, t2, [100] * E, list(range(E)), keep_fraction=0.50, pin_fraction_of_kept=0.15
        )
        alloc = V4TierSlotAllocator(t1, t2, pinned, nc1, nc2, half_life=512.0)
        for pe in preload:
            alloc.allocate_for(pe)
        lp = V4LayerPager.__new__(V4LayerPager)
        lp.E = E
        lp.alloc = alloc

        for _ in range(1500):
            ids = torch.tensor([[rng.randrange(E) for _ in range(8)] for _ in range(8)], dtype=torch.int32)
            plan = lp.plan_prefill_waves(ids)
            if plan is None:
                continue
            _, cold_waves = plan
            for cw in cold_waves:
                prot = set(cw)
                for e in cw:
                    if not alloc.is_resident(e):
                        alloc.allocate_for(e, protected=prot, boost_on_install=True)
        max_sc = float(alloc.score.max())
        self.assertTrue(math.isfinite(max_sc), f"Score overflowed: {max_sc}")
        self.assertLessEqual(max_sc, alloc.steady_sum + 1e-6)

    def test_lexicon_proxy_smart_auto_mode_routing(self):
        from lex4 import proxy as mod

        def _route(payload):
            out, _, meta = mod.prepare_chat_request(
                "/v1/chat/completions",
                json.dumps(payload).encode(),
                enable_auto_mode=True,
                default_max_thinking_tokens=512,
            )
            return json.loads(out), meta

        # 1. Context compression (enable_thinking=False) -> auto fast
        p1, m1 = _route({
            "model": "GLM-5.3-Flash",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Summarize this 20K conversation history... " + ("x" * 300)}],
        })
        self.assertEqual(m1["lexicon_mode"], "fast")
        self.assertEqual(m1["mode_source"], "auto:enable_thinking_false")
        self.assertEqual(p1["vllm_xargs"]["lexicon_mode"], "fast")

        # 2. Trivial personal log with tools attached -> auto fast (both turns!)
        tools = [{"type": "function", "function": {"name": "diary_log", "parameters": {}}}]
        p2, m2 = _route({
            "model": "GLM-5.3-Flash",
            "tools": tools,
            "messages": [{"role": "user", "content": "log my weight 185.4 lbs"}],
        })
        self.assertEqual(m2["lexicon_mode"], "fast")
        self.assertEqual(m2["mode_source"], "auto:quick_action")

        p2b, m2b = _route({
            "model": "GLM-5.3-Flash",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "log my weight 185.4 lbs"},
                {"role": "assistant", "content": ""},
                {"role": "tool", "content": "OK: appended 2026-12-04 weight=185.4"},
            ],
        })
        self.assertEqual(m2b["lexicon_mode"], "fast")

        # 3. Large tool result -> balanced (never drops to fast!)
        _, m3 = _route({
            "model": "GLM-5.3-Flash",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "check my logs"},
                {"role": "tool", "content": "log line\n" * 400},
            ],
        })
        self.assertEqual(m3["lexicon_mode"], "balanced")
        self.assertEqual(m3["mode_source"], "auto:large_tool_result")

        # 4. Short casual chat without tools -> auto fast
        _, m4 = _route({
            "model": "GLM-5.3-Flash",
            "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
        })
        self.assertEqual(m4["lexicon_mode"], "fast")
        self.assertEqual(m4["mode_source"], "auto:short_chat")

        # 5. Hard coding / math / high effort -> stays balanced (never auto-fast!)
        for prompt in [
            "Write a Python function for binary search.",
            "Find the remainder when 7^2026 is divided by 100.",
            "Debug this Traceback in my FastAPI server.",
        ]:
            _, mh = _route({"model": "GLM-5.3-Flash", "messages": [{"role": "user", "content": prompt}]})
            self.assertEqual(mh["lexicon_mode"], "balanced", f"Should stay balanced for: {prompt}")

        _, meff = _route({
            "model": "GLM-5.3-Flash",
            "chat_template_kwargs": {"reasoning_effort": "high"},
            "messages": [{"role": "user", "content": "Hi"}],
        })
        self.assertEqual(meff["lexicon_mode"], "balanced")
        self.assertEqual(meff["mode_source"], "auto:high_effort")

        # 6. Explicit /exact or API override ALWAYS wins over auto-mode
        p6, m6 = _route({
            "model": "GLM-5.3-Flash",
            "messages": [{"role": "user", "content": "/exact Hi"}],
        })
        self.assertEqual(m6["lexicon_mode"], "exact")
        self.assertEqual(m6["mode_source"], "prefix")
        self.assertEqual(p6["vllm_xargs"]["lexicon_mode"], "exact")

        _, m7 = _route({
            "model": "GLM-5.3-Flash",
            "lexicon_mode": "balanced",
            "messages": [{"role": "user", "content": "Thanks!"}],
        })
        self.assertEqual(m7["lexicon_mode"], "balanced")
        self.assertEqual(m7["mode_source"], "api")


if __name__ == "__main__":
    unittest.main()
