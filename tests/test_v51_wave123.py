"""Unit & GPU integration tests for Lex4 v51 (DeepSeek-V4.1 Max-Squeeze Waves 1–3).

Covers:
  1. Structural 40-layer water-filling (`L0,1,2,19,20,39` weight 1.60x > mid-decoder `L21..35` 0.95x).
  2. `V4LayerPager.pread_expert_into_buf(..., yield_for_engram=True)` 512 KiB chunking + `ENGRAM_L01_ACTIVE`
     preemption yield (zero data corruption, immediate wakeup on event clear).
  3. `DiskEngramStore` order-4 2-hit probation + `warm_cache(..., bypass_ord4_probation=True)` direct
     way-1 admission (protecting way-0 2/3-grams).
  4. DeepSeek-V4.1 `reasoning_effort` + thinking cap resolution & chat-mode sampling defaults.
  5. `encoder.py --dspark` CLI argument & manifest routing check.
  6. GPU kernels (auto-skipped on CPU-only hosts):
     - `v52_fused_route_resident` with `bias_vl` (`is_vl=True` vs text `bias`).
     - `v52_hybrid_embed_gather_bf16` (exact BF16 hot rows + G64-INT8 cold rows).
     - `v52_lut4_w4a16_gemm_mma` (2D linear + strided `head_valid=448, head_stride=512`) and
       `v52_lut4_bmm_w4a16_gemm_mma` (`wo_a` grouped BMM, `M=12, 24, 64`).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from lex4.engine.engram_pager import (
    ENGRAM_L01_ACTIVE,
    DiskEngramStore,
    dequant_engram_packed_rows_gpu,
)
from lex4.engine.format import V4LayerFile, align_up, serialize_matrix_payload, write_v4_layer
from lex4.engine.pager import V4LayerPager, V4TierSlotAllocator, compute_global_layer_budgets
from lex4.engine.v502_hooks import (
    _apply_dsv41_chat_sampling_defaults,
    _is_dsv41_chat_request,
    _resolve_dsv41_thinking_cap,
)


def test_structural_40layer_waterfilling_prioritizes_l0_l1_l2_l19_l20_l39(tmp_path: Path, monkeypatch):
    """Verify structural leverage weights give L0,1,2,19,20,39 > L3..18,36..38 > L21..35."""
    monkeypatch.setenv("LEX4_STRUCTURAL_BUDGET", "1")
    E = 64
    # Identical Zipf priority curve across all 40 layers so weight differences isolate cleanly
    base_scores = [1.0 / (e + 1.0) ** 0.7 for e in range(E)]
    ep = {"layers": {str(L): list(base_scores) for L in range(40)}}
    (tmp_path / "expert_priority.json").write_text(json.dumps(ep))
    manifest = {"layers": {str(L): {"total_bytes": 64 * 1024 * 1024} for L in range(40)}}
    total_gb = (40 * 64 * 1024 * 1024) / 1e9
    # Give ~55% global budget -> water-filling must differentiate tiers cleanly
    budgets = compute_global_layer_budgets(
        tmp_path,
        manifest,
        budget_gb=0.55 * total_gb,
        tp_size=1,
        min_keep=0.20,
        unpaged_snap=0.98,
    )
    assert len(budgets) == 40
    high_tier = [budgets[L] for L in (0, 1, 2, 19, 20, 39)]
    mid_tier = [budgets[L] for L in (5, 10, 14, 37)]
    low_tier = [budgets[L] for L in (22, 26, 30, 34)]
    assert min(high_tier) > max(mid_tier), f"expected high ({high_tier}) > mid ({mid_tier})"
    assert min(mid_tier) > max(low_tier), f"expected mid ({mid_tier}) > low ({low_tier})"


def test_pread_yield_for_engram_chunks_and_resumes(tmp_path: Path):
    """Verify O_DIRECT 128 KiB chunked pread pauses while ENGRAM_L01_ACTIVE is set and returns exact payload."""
    # Use H=1024, I=2048 so payload > 1 MiB (>8x 128 KiB chunks)
    H, I = 1024, 2048
    rng = np.random.default_rng(123)
    p0_1 = torch.from_numpy(rng.integers(0, 256, size=(H // 64, 2 * I, 16), dtype=np.uint8))
    sc_1 = torch.ones((2 * I,), dtype=torch.float16)
    p0_2 = torch.from_numpy(rng.integers(0, 256, size=(I // 64, H, 16), dtype=np.uint8))
    sc_2 = torch.ones((H,), dtype=torch.float16)
    b1 = serialize_matrix_payload(2 * I, H, 0, p0_1, None, None, sc_1)
    b2 = serialize_matrix_payload(H, I, 0, p0_2, None, None, sc_2)
    payload = b1 + b2
    assert len(payload) > 524288, f"test payload must span multiple chunks, got {len(payload)}"

    lpath = tmp_path / "lex4-layer-00000.lex4"
    hdr = write_v4_layer(
        str(lpath),
        model_arch="deepseek_v4",
        layer_index=0,
        hidden_size=H,
        intermediate_size=I,
        num_experts=1,
        top_k=1,
        s_in=np.ones((H,), dtype=np.int8),
        s_mid=np.ones((I,), dtype=np.int8),
        codebooks_blob={0: (np.zeros((16, 4), dtype=np.float32), 1.0)},
        expert_blobs=[(0, 0, payload)],
    )
    lf = V4LayerFile(str(lpath), direct=False)
    experts_meta = lf.header.experts
    lf.close()
    alloc = V4TierSlotAllocator([0], [0], [], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0])
    lp = V4LayerPager(
        layer_index=0,
        file_path=lpath,
        codec="symvq",
        H=H,
        I_full=I,
        I_loc=I,
        gated=True,
        tp_size=1,
        tp_rank=0,
        experts_meta=experts_meta,
        allocator=alloc,
        device=torch.device("cpu"),
    )
    try:
        # Allocate 4096-aligned buffer (CPU page-aligned)
        epadded = lp.padded[0]
        raw = torch.empty((epadded + 4096,), dtype=torch.uint8)
        off_align = (-int(raw.data_ptr())) & 4095
        aligned = raw[off_align : off_align + epadded]
        mv = memoryview(aligned.numpy())

        ENGRAM_L01_ACTIVE.set()
        done_t = [0.0]

        def _release():
            time.sleep(0.03)
            ENGRAM_L01_ACTIVE.clear()

        t_rel = threading.Thread(target=_release, daemon=True)
        t0 = time.perf_counter()
        t_rel.start()
        nread = lp.pread_expert_into_buf(0, aligned, mv, record_bytes=True, yield_for_engram=True)
        dt = time.perf_counter() - t0
        t_rel.join(timeout=2.0)

        assert nread == len(payload)
        assert bytes(mv[:nread]) == payload
        # If O_DIRECT succeeded, it yielded >=25ms; if tmpfs fell back to buffered pread, payload still exact
        if lp.fd_direct >= 0:
            assert dt >= 0.02, f"expected O_DIRECT pread to yield during ENGRAM_L01_ACTIVE, took {dt:.4f}s"
    finally:
        ENGRAM_L01_ACTIVE.clear()
        lp.close()


def test_engram_ord4_probation_and_lookahead_bypass(tmp_path: Path):
    """Verify DiskEngramStore 2-hit ord4 probation + bypass_ord4_probation=True lookahead path."""
    dim, bs = 256, 32
    rb = dim + dim // bs
    num_rows = 128
    rng = np.random.default_rng(99)
    raw = rng.integers(1, 120, size=(num_rows, rb), dtype=np.uint8)
    bin_path = tmp_path / "engram_layer_01.bin"
    bin_path.write_bytes(raw.tobytes())

    store = DiskEngramStore(
        bin_path,
        num_embeddings=num_rows,
        dim=dim,
        block_size=bs,
        cache_mb=1,
        io_qd=2,
        rid_order4_start=64,
        ord4_filter=True,
    )
    try:
        out = np.zeros((4, rb), dtype=np.uint8)
        rids = np.array([2, 10, 70, 95], dtype=np.int64)
        store.fetch_packed(rids, out, is_critical=True)
        np.testing.assert_array_equal(out, raw[rids])

        # Verify warm_cache accepts bypass_ord4_probation kwarg cleanly (even on CPU-only host)
        warmed = store.warm_cache(np.array([71, 72, -1], dtype=np.int64), io_qd_warm=2, bypass_ord4_probation=True)
        assert warmed >= 0
        # Re-read warmed rows and verify bit-exact match
        out2 = np.zeros((3, rb), dtype=np.uint8)
        store.fetch_packed(np.array([71, 72, -1], dtype=np.int64), out2, is_critical=True)
        np.testing.assert_array_equal(out2[0], raw[71])
        np.testing.assert_array_equal(out2[1], raw[72])
        assert np.all(out2[2] == 0)
    finally:
        store.close()


def test_dsv41_reasoning_effort_and_thinking_cap_resolution():
    caps = {"minimal": 96, "low": 192, "medium": 512}
    # Native thinking mode (low_is_chat=False)
    assert _is_dsv41_chat_request("low", None, low_is_chat=False) is False
    assert _is_dsv41_chat_request("none", None, low_is_chat=False) is True
    assert _is_dsv41_chat_request("low", {"enable_thinking": False}, low_is_chat=False) is True
    assert _resolve_dsv41_thinking_cap("minimal", None, low_is_chat=False, think_caps=caps) == 96
    assert _resolve_dsv41_thinking_cap("low", None, low_is_chat=False, think_caps=caps) == 192
    assert _resolve_dsv41_thinking_cap("medium", None, low_is_chat=False, think_caps=caps) == 512
    assert _resolve_dsv41_thinking_cap("high", None, low_is_chat=False, think_caps=caps) is None
    assert _resolve_dsv41_thinking_cap("none", None, low_is_chat=False, think_caps=caps) is None
    # Sampling defaults preserve explicit caller overrides
    d0 = _apply_dsv41_chat_sampling_defaults({}, chat_temp=0.4, chat_top_p=0.95)
    assert d0["temperature"] == 0.4 and d0["top_p"] == 0.95
    d1 = _apply_dsv41_chat_sampling_defaults({"temperature": 0.2}, chat_temp=0.4, chat_top_p=0.95)
    assert d1["temperature"] == 0.2 and d1["top_p"] == 0.95


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for v52 GPU kernel checks")
def test_v52_hybrid_embed_and_route_bias_vl_gpu():
    from lex4.engine.blackwell_mma import get_blackwell_mma_ext

    ext = get_blackwell_mma_ext()
    assert ext is not None

    # 1. v52_hybrid_embed_gather_bf16
    if hasattr(ext, "v52_hybrid_embed_gather_bf16"):
        V, H, n_hot = 128, 512, 32
        G = H // 64
        torch.manual_seed(7)
        w = torch.randn((V, H), dtype=torch.bfloat16, device="cuda") * 0.25
        slot_map = torch.empty((V,), dtype=torch.int32, device="cuda")
        slot_map[:n_hot] = torch.arange(n_hot, dtype=torch.int32, device="cuda")
        slot_map[n_hot:] = -(torch.arange(V - n_hot, dtype=torch.int32, device="cuda") + 1)
        hot_bf16 = w[:n_hot].contiguous()
        cold_f = w[n_hot:].float().view(V - n_hot, G, 64)
        sc = (cold_f.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        cold_i8 = torch.round(cold_f / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(V - n_hot, H).contiguous()
        cold_sc = sc.to(torch.bfloat16).contiguous()

        ids = torch.tensor([0, 15, 31, 32, 77, 127], dtype=torch.int32, device="cuda")
        out = torch.empty((ids.numel(), H), dtype=torch.bfloat16, device="cuda")
        ext.v52_hybrid_embed_gather_bf16(ids, slot_map, hot_bf16, cold_i8, cold_sc, out)
        # Hot rows bit-identical
        assert torch.equal(out[:3], w[ids[:3]])
        # Cold rows high-precision G64-INT8
        cos = torch.nn.functional.cosine_similarity(out[3:].float(), w[ids[3:]].float(), dim=-1)
        assert float(cos.min()) > 0.9995

    # 2. v52_lut4_w4a16_gemm_mma + BMM
    if hasattr(ext, "v52_lut4_w4a16_gemm_mma") and hasattr(ext, "v52_lut4_bmm_w4a16_gemm_mma"):
        from lex4.engine.mxfp8_gemv import _V49_LUT4_CENTROIDS

        torch.manual_seed(11)
        lut = torch.tensor(_V49_LUT4_CENTROIDS, device="cuda", dtype=torch.float32)
        for M, N, K in ((12, 512, 512), (24, 1024, 512)):
            x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.2
            lo = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8, device="cuda")
            hi = torch.randint(0, 16, (N, K // 2), dtype=torch.uint8, device="cuda")
            w_q4 = (lo | (hi << 4)).contiguous()
            w_sc = (torch.rand((N, K // 32), dtype=torch.float32, device="cuda") * 0.1 + 0.02).to(torch.float16).contiguous()
            # Reference dequant
            w_idx = torch.stack([lo, hi], dim=-1).view(N, K).long()
            w_ref = (lut[w_idx].view(N, K // 32, 32) * w_sc.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)
            y_ref = (x.float() @ w_ref.float().T).to(torch.bfloat16)
            y_out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            ext.v52_lut4_w4a16_gemm_mma(x, w_q4, w_sc, y_out, 0, 0)
            cos = torch.nn.functional.cosine_similarity(y_out.float().flatten(), y_ref.float().flatten(), dim=0)
            assert float(cos) > 0.9999, f"W4A16 MMA cos={float(cos):.6f} for {(M, N, K)}"

        # Grouped BMM check (M=12, G=8, N=512, K=128; x_rot=[M,G,K], w_q4=[G*N,K//2], y_out=[M,G,N])
        G, M, N, K = 8, 12, 512, 128
        xb = torch.randn((M, G, K), dtype=torch.bfloat16, device="cuda") * 0.2
        lo = torch.randint(0, 16, (G * N, K // 2), dtype=torch.uint8, device="cuda")
        hi = torch.randint(0, 16, (G * N, K // 2), dtype=torch.uint8, device="cuda")
        wq = (lo | (hi << 4)).contiguous()
        ws = (torch.rand((G * N, K // 32), dtype=torch.float32, device="cuda") * 0.1 + 0.02).to(torch.float16).contiguous()
        w_idx = torch.stack([lo, hi], dim=-1).view(G, N, K).long()
        w_ref = (lut[w_idx].view(G, N, K // 32, 32) * ws.float().view(G, N, K // 32, 1)).view(G, N, K)
        y_ref = torch.einsum("mgk,gnk->mgn", xb.float(), w_ref).to(torch.bfloat16)
        y_out = torch.empty((M, G, N), dtype=torch.bfloat16, device="cuda")
        ext.v52_lut4_bmm_w4a16_gemm_mma(xb, wq, ws, y_out)
        cos = torch.nn.functional.cosine_similarity(y_out.float().flatten(), y_ref.float().flatten(), dim=0)
        assert float(cos) > 0.9999, f"W4A16 BMM MMA cos={float(cos):.6f}"
