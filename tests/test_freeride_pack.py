"""Unit tests for Free-Ride Coalesced Top-K (`v46_pack_decode_groups_freeride`) and decode topology hooks."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch

    HAS_TORCH = True
    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    HAS_TORCH = False
    HAS_CUDA = False


@unittest.skipUnless(HAS_TORCH, "torch not installed on host")
class TestFreerideTopology(unittest.TestCase):
    def test_qlen_and_auto_layer_protection(self) -> None:
        from lex4.engine.runtime import (
            LexiconV4MoELayer,
            get_active_decode_qlen,
            set_active_decode_qlen,
            set_model_layer_topology,
        )

        prev = set_active_decode_qlen(8)
        try:
            self.assertEqual(get_active_decode_qlen(), 8)
            self.assertEqual(set_active_decode_qlen(1), 8)
            self.assertEqual(get_active_decode_qlen(), 1)
        finally:
            set_active_decode_qlen(prev)

        set_model_layer_topology(last_moe_layer=39, aux_tap_layers=(19, 23, 27, 31, 35))
        dummy = object.__new__(LexiconV4MoELayer)
        dummy._freeride_protect_explicit = None
        protected = []
        for idx in range(40):
            dummy.layer_index = idx
            if dummy._is_freeride_protected():
                protected.append(idx)
        # Early 0,1 + pre-tap layers 18,22,26,30,34 + final layer 39
        self.assertEqual(protected, [0, 1, 18, 22, 26, 30, 34, 39])

        dummy._freeride_protect_explicit = {0, 1, 39}
        dummy.layer_index = 18
        self.assertFalse(dummy._is_freeride_protected())
        dummy.layer_index = 39
        self.assertTrue(dummy._is_freeride_protected())

    def test_early_exit_disabled_by_default(self) -> None:
        from lex4.engine import early_exit

        old_tau = os.environ.pop("LEX4_EARLY_EXIT_TAU", None)
        old_log = os.environ.pop("LEX4_EARLY_EXIT_LOG", None)
        try:
            early_exit._EE_STATE["hooked"] = False
            early_exit.install_hooks({})
            self.assertFalse(early_exit._EE_STATE["hooked"])
        finally:
            if old_tau is not None:
                os.environ["LEX4_EARLY_EXIT_TAU"] = old_tau
            if old_log is not None:
                os.environ["LEX4_EARLY_EXIT_LOG"] = old_log


def _unpack_groups(
    u_loc: "torch.Tensor",
    u_m0: "torch.Tensor",
    u_mlen: "torch.Tensor",
    n_tasks: int,
    sorted_tok: "torch.Tensor",
    sorted_w: "torch.Tensor",
) -> dict[int, dict[int, float]]:
    """Reconstruct {tok: {expert_id: weight}} from packed decode tasks (when e_to_loc[e] == e)."""
    per_tok: dict[int, dict[int, float]] = {}
    ul = u_loc[:n_tasks].cpu().tolist()
    m0 = u_m0[:n_tasks].cpu().tolist()
    ml = u_mlen[:n_tasks].cpu().tolist()
    st = sorted_tok.cpu().tolist()
    sw = sorted_w.cpu().tolist()
    for e, s, ln in zip(ul, m0, ml):
        for pos in range(s, s + ln):
            t = st[pos]
            w = sw[pos]
            per_tok.setdefault(t, {})[e] = per_tok.get(t, {}).get(e, 0.0) + w
    return per_tok


@unittest.skipUnless(HAS_CUDA, "CUDA GPU required")
class TestFreerideCudaKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from lex4.engine.blackwell_mma import get_blackwell_mma_ext

        cls.ext = get_blackwell_mma_ext()
        cls.dev = torch.device("cuda")

    def _run_pack(
        self,
        topk_ids: "torch.Tensor",
        topk_w: "torch.Tensor",
        *,
        E: int = 256,
        anchor_stride: int = 8,
        keep_k: int = 4,
        max_tail_w: float = 1.0,
        renorm: bool = False,
        alive_mask: "torch.Tensor | None" = None,
        use_v43: bool = False,
    ):
        T, K = topk_ids.shape
        M = T * K
        dev = self.dev
        e_tier = torch.zeros((E,), dtype=torch.int32, device=dev)
        e_loc = torch.arange(E, dtype=torch.int32, device=dev)
        empty_u8 = torch.empty((0,), dtype=torch.uint8, device=dev)
        n_hit = torch.empty((1,), dtype=torch.int32, device=dev)
        st = torch.empty((M,), dtype=torch.int32, device=dev)
        sw = torch.empty((M,), dtype=torch.float32, device=dev)
        cap = 512
        ut1 = torch.empty((cap,), dtype=torch.int32, device=dev)
        ul1 = torch.empty((cap,), dtype=torch.int32, device=dev)
        ut2 = torch.empty((cap,), dtype=torch.int32, device=dev)
        ul2 = torch.empty((cap,), dtype=torch.int32, device=dev)
        um0 = torch.empty((cap,), dtype=torch.int32, device=dev)
        uml = torch.empty((cap,), dtype=torch.int32, device=dev)
        nt = torch.empty((1,), dtype=torch.int32, device=dev)
        if use_v43:
            self.ext.v43_pack_decode_groups(
                topk_ids.reshape(-1).to(torch.int32).contiguous(),
                topk_w.reshape(-1).to(torch.float32).contiguous(),
                e_tier, e_loc, e_tier, e_loc,
                empty_u8, n_hit, st, sw,
                ut1, ul1, ut2, ul2, um0, uml, nt,
                E, K,
            )
        else:
            am = alive_mask if alive_mask is not None else empty_u8
            self.ext.v46_pack_decode_groups_freeride(
                topk_ids.reshape(-1).to(torch.int32).contiguous(),
                topk_w.reshape(-1).to(torch.float32).contiguous(),
                e_tier, e_loc, e_tier, e_loc,
                empty_u8, n_hit, st, sw,
                ut1, ul1, ut2, ul2, um0, uml, nt,
                am,
                E, K, anchor_stride, keep_k, float(max_tail_w), bool(renorm),
            )
        torch.cuda.synchronize()
        nt_v = int(nt.item())
        nh_v = int(n_hit.item())
        per_tok = _unpack_groups(ul1, um0, uml, nt_v, st, sw)
        unique_e = sorted(set(ul1[:nt_v].cpu().tolist()))
        return per_tok, unique_e, nt_v, nh_v

    def test_exact_equivalence_when_disabled(self) -> None:
        torch.manual_seed(42)
        T, K, E = 16, 8, 256
        ids = torch.stack([torch.randperm(E, device=self.dev)[:K] for _ in range(T)]).to(torch.int32)
        w = torch.softmax(torch.randn((T, K), device=self.dev), dim=-1).to(torch.float32)

        ref_tok, ref_u, ref_nt, ref_nh = self._run_pack(ids, w, E=E, use_v43=True)
        for stride, kk in ((1, 4), (8, 0), (8, 8)):
            got_tok, got_u, got_nt, got_nh = self._run_pack(ids, w, E=E, anchor_stride=stride, keep_k=kk)
            self.assertEqual(got_nt, ref_nt)
            self.assertEqual(got_nh, ref_nh)
            self.assertEqual(got_u, ref_u)
            self.assertEqual(got_tok, ref_tok)

    def test_unsorted_weights_freeride_and_anchor_immunity(self) -> None:
        # 2 requests x qlen=4 (T=8). Anchors at t=0, 4.
        # Put highest weights at slots 4..7 (intentionally unsorted!) to verify exact rank selection.
        E, K = 256, 8
        ids = torch.tensor(
            [
                # Req 0 anchor (t=0): all 8 mandatory -> {10..17}
                [10, 11, 12, 13, 14, 15, 16, 17],
                # Req 0 draft 1 (t=1): top-4 by weight are slots 4..7 ({20,21,22,23});
                # weak tails are slots 0..3: {10, 11} overlap anchor (FREE-RIDE!), {100, 101} unshared (DROP!)
                [10, 11, 100, 101, 20, 21, 22, 23],
                # Req 0 draft 2 (t=2): top-4 are {30,31,32,33}; weak tails: {20} overlaps draft 1 mand (FREE-RIDE!),
                # {102} has w=0.09 >= max_tail_w rescue test, {103, 104} unshared (DROP!)
                [20, 102, 103, 104, 30, 31, 32, 33],
                # Req 0 draft 3 (t=3): top-4 are {40,41,42,43}; weak tails {105,106,107,108} all unshared (DROP!)
                [105, 106, 107, 108, 40, 41, 42, 43],
                # Req 1 anchor (t=4): all 8 mandatory -> {50..57}
                [50, 51, 52, 53, 54, 55, 56, 57],
                # Req 1 draft 1..3
                [50, 110, 111, 112, 60, 61, 62, 63],
                [51, 113, 114, 115, 70, 71, 72, 73],
                [10, 116, 117, 118, 80, 81, 82, 83],
            ],
            dtype=torch.int32,
            device=self.dev,
        )
        w = torch.tensor(
            [
                [0.05, 0.06, 0.07, 0.08, 0.15, 0.17, 0.20, 0.22],
                [0.04, 0.05, 0.06, 0.07, 0.16, 0.18, 0.21, 0.23],
                [0.03, 0.09, 0.04, 0.05, 0.17, 0.18, 0.21, 0.23],
                [0.04, 0.05, 0.06, 0.07, 0.16, 0.18, 0.21, 0.23],
                [0.05, 0.06, 0.07, 0.08, 0.15, 0.17, 0.20, 0.22],
                [0.04, 0.05, 0.06, 0.07, 0.16, 0.18, 0.21, 0.23],
                [0.04, 0.05, 0.06, 0.07, 0.16, 0.18, 0.21, 0.23],
                [0.04, 0.05, 0.06, 0.07, 0.16, 0.18, 0.21, 0.23],
            ],
            dtype=torch.float32,
            device=self.dev,
        )

        # Case 1: Pure Free-Ride (keep_k=4, max_tail_w=1.0, renorm=False)
        per_tok, uniq, _, _ = self._run_pack(ids, w, E=E, anchor_stride=4, keep_k=4, max_tail_w=1.0, renorm=False)
        # Anchors 0 and 4: 100% exact 8/8 experts with exact unscaled weights
        self.assertEqual(set(per_tok[0].keys()), set(range(10, 18)))
        self.assertEqual(set(per_tok[4].keys()), set(range(50, 58)))
        for k in range(8):
            self.assertAlmostEqual(per_tok[0][int(ids[0, k])], float(w[0, k]), places=6)
            self.assertAlmostEqual(per_tok[4][int(ids[4, k])], float(w[4, k]), places=6)
        # Draft t=1: keeps mandatory {20..23} + free-ride {10, 11}, drops {100, 101}
        self.assertEqual(set(per_tok[1].keys()), {10, 11, 20, 21, 22, 23})
        self.assertAlmostEqual(per_tok[1][10], 0.04, places=6)  # unscaled a=1.0!
        # Draft t=2: keeps mandatory {30..33} + free-ride {20}, drops {102,103,104}
        self.assertEqual(set(per_tok[2].keys()), {20, 30, 31, 32, 33})
        # Draft t=3: keeps only mandatory {40..43}
        self.assertEqual(set(per_tok[3].keys()), {40, 41, 42, 43})
        # Draft t=7: cross-request free-ride on anchor 0's expert 10!
        self.assertEqual(set(per_tok[7].keys()), {10, 80, 81, 82, 83})
        # Total unique experts strictly equals mandatory union (16 anchor + 6*4 draft = 40 vs 57 exact!)
        expected_mand = set(range(10, 18)) | set(range(50, 58)) | {20, 21, 22, 23, 30, 31, 32, 33, 40, 41, 42, 43, 60, 61, 62, 63, 70, 71, 72, 73, 80, 81, 82, 83}
        self.assertEqual(set(uniq), expected_mand)

        # Case 2: Weight rescue (max_tail_w=0.085) + renorm=True
        per_tok2, uniq2, _, _ = self._run_pack(ids, w, E=E, anchor_stride=4, keep_k=4, max_tail_w=0.085, renorm=True)
        # Expert 102 on t=2 has w=0.09 >= 0.085 -> rescued!
        self.assertIn(102, per_tok2[2])
        self.assertIn(102, uniq2)
        # Sum of kept weights on draft rows renormalizes to sum(w[t]) = 1.0
        self.assertAlmostEqual(sum(per_tok2[1].values()), float(w[1].sum()), places=5)
        self.assertAlmostEqual(sum(per_tok2[3].values()), float(w[3].sum()), places=5)

    def test_alive_mask_drops_dead_drafts_keeps_anchors(self) -> None:
        E, K = 256, 8
        ids = torch.arange(8 * K, dtype=torch.int32, device=self.dev).view(8, K)
        w = torch.full((8, K), 1.0 / K, dtype=torch.float32, device=self.dev)
        # Deliberately set alive_mask[0] = 0 (anchor must ignore!) and alive_mask[2,3,6,7] = 0 (dead drafts!)
        alive = torch.tensor([0, 1, 0, 0, 1, 1, 0, 0], dtype=torch.uint8, device=self.dev)

        per_tok, uniq, _, nh = self._run_pack(
            ids, w, E=E, anchor_stride=4, keep_k=4, max_tail_w=1.0, alive_mask=alive
        )
        # Anchors 0 and 4: both 100% alive with 8 experts
        self.assertEqual(len(per_tok[0]), 8)
        self.assertEqual(len(per_tok[4]), 8)
        # Alive drafts 1 and 5: 4 mandatory experts each
        self.assertEqual(len(per_tok[1]), 4)
        self.assertEqual(len(per_tok[5]), 4)
        # Dead drafts 2, 3, 6, 7: completely dropped (0 slots, 0 unique experts!)
        for dead_t in (2, 3, 6, 7):
            self.assertNotIn(dead_t, per_tok)
        self.assertEqual(nh, 8 + 4 + 8 + 4)
        self.assertEqual(len(uniq), 24)


if __name__ == "__main__":
    unittest.main()
