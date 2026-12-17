"""Unit & GPU integration tests for DeepSeek-V4.1-Flash-1214 1x Spark support in Lex4.

Covers:
  1. Bit-exact OCP MXFP4 E2M1 block-32 + UE8M0 dequantizer vs official FP4_TABLE formula.
  2. `sqrtsoftplus` routing across PyTorch reference, `reroute_to_resident`, and CUDA
     `v43_fused_route_resident` (`score_mode=2`, `E=384`, `top_k=6`, `scale=1.5`).
  3. 7-tier `trellis_l14_v3` `V4TierSlotAllocator` & `compute_layer_cache_plan` (tiers 0..6)
     plus `O_DIRECT`-padded `V4LayerPager` for `H=5120, I=2304` (non-4096-aligned payload).
  4. `DirectMappedRowCache`, `DiskEngramStore`, and bit-exact `dequant_engram_packed_rows_gpu`
     (including out-of-bounds / negative row guards).
  5. `H=5120` `v47_lmhead_2stage_exact` and `v44_quant_bf16_to_fp8_row` (1-pass `K <= 6144`).
  6. `_extract_trunk_layer_index` exclusion of `mtp.` / `dspark.` / `draft.` layers.
  7. End-to-end synthetic DeepSeek-V4.1-shaped (`E=32`, `H=5120`, `I=2304`, `top_k=6`,
     `swiglu_limit=10.0`) data-free `trellis_l14_v3` encode -> `.lex4` -> paged + unpaged GPU
     forward verification!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lex4.engine.encoder import dequant_mxfp4_block32, parse_moe_model_spec, route_tokens
from lex4.engine.engram_pager import (
    DirectMappedRowCache,
    DiskEngramStore,
    dequant_engram_packed_rows_gpu,
    pack_engram_nvme,
    prune_non_moe_checkpoint,
)
from lex4.engine.format import align_up, serialize_matrix_payload, write_v4_layer
from lex4.engine.pager import (
    V4GlobalPager,
    V4TierSlotAllocator,
    compute_layer_cache_plan,
    fused_route_resident_cuda,
    reroute_to_resident,
)
from lex4.engine.vllm_plugin import _extract_trunk_layer_index


def test_extract_trunk_layer_index_excludes_dspark_and_mtp():
    assert _extract_trunk_layer_index("model.layers.0.ffn.experts") == 0
    assert _extract_trunk_layer_index("language_model.model.layers.39.ffn.experts") == 39
    assert _extract_trunk_layer_index("layers.14.ffn.experts") == 14
    assert _extract_trunk_layer_index("mtp.0.ffn.experts") is None
    assert _extract_trunk_layer_index("model.mtp.layers.0.ffn.experts") is None
    assert _extract_trunk_layer_index("dspark.layers.0.ffn.experts") is None
    assert _extract_trunk_layer_index("model.dspark.layers.1.ffn.experts") is None
    assert _extract_trunk_layer_index("draft.layers.0.ffn.experts") is None


def test_mxfp4_block32_bit_exact():
    fp4_tbl = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    rng = np.random.default_rng(42)
    out_dim, in_dim = 64, 128
    lo = rng.integers(0, 16, size=(out_dim, in_dim // 2), dtype=np.uint8)
    hi = rng.integers(0, 16, size=(out_dim, in_dim // 2), dtype=np.uint8)
    packed = lo | (hi << 4)
    sc_u8 = rng.integers(120, 134, size=(out_dim, in_dim // 32), dtype=np.uint8)

    got = dequant_mxfp4_block32(torch.from_numpy(packed), torch.from_numpy(sc_u8)).float().numpy()

    ref = np.zeros((out_dim, in_dim), dtype=np.float32)
    for r in range(out_dim):
        for c2 in range(in_dim // 2):
            v_lo = fp4_tbl[int(lo[r, c2])]
            v_hi = fp4_tbl[int(hi[r, c2])]
            b_idx = (2 * c2) // 32
            sc = 2.0 ** (int(sc_u8[r, b_idx]) - 127)
            ref[r, 2 * c2] = v_lo * sc
            ref[r, 2 * c2 + 1] = v_hi * sc
    ref_bf16 = torch.from_numpy(ref).to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(got, ref_bf16)


def test_7tier_allocator_and_cache_plan():
    E = 384
    tier_fc1 = [6 if e < 16 else (3 if e < 96 else 0) for e in range(E)]
    tier_fc2 = [5 if e < 16 else (3 if e < 96 else 0) for e in range(E)]
    lengths = [10000 + 1000 * (tier_fc1[e] + tier_fc2[e]) for e in range(E)]
    order = list(range(E))

    pinned, n_c1, n_c2, preload = compute_layer_cache_plan(
        tier_fc1, tier_fc2, lengths, order, keep_fraction=0.55, n_tiers=7
    )
    assert len(n_c1) == 7 and len(n_c2) == 7
    assert len(pinned) > 0 and len(preload) > 0

    alloc = V4TierSlotAllocator(tier_fc1, tier_fc2, pinned, n_c1, n_c2)
    assert alloc.n_tiers == 7
    for e in preload:
        s1, s2, ev = alloc.allocate_for(e)
        assert s1 >= 0 and s2 >= 0 and ev == []
    # Force an eviction on tier 0 and tier 3
    cold_t0 = [e for e in range(E) if not alloc.is_resident(e) and tier_fc1[e] == 0][0]
    s1, s2, ev = alloc.allocate_for(cold_t0)
    assert s1 >= 0 and s2 >= 0 and len(ev) >= 1


def test_engram_cache_store_and_packer(tmp_path: Path):
    from safetensors.torch import save_file

    dim, bs = 256, 32
    n_sc = dim // bs
    rb = dim + n_sc
    num_rows = 256

    rng = np.random.default_rng(7)
    w_raw = rng.integers(0, 120, size=(num_rows, dim), dtype=np.uint8)
    s_raw = rng.integers(123, 131, size=(num_rows, n_sc), dtype=np.uint8)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({
        "text_config": {"engram_layer_ids": [1], "engram_head_dim": dim}
    }))
    w_fp8 = torch.from_numpy(w_raw).view(torch.float8_e4m3fn)
    s_u8 = torch.from_numpy(s_raw)
    dense_w = torch.randn(16, 16, dtype=torch.bfloat16)
    moe_w = torch.randint(0, 255, (16, 16), dtype=torch.uint8)
    mtp_w = torch.randint(0, 255, (16, 16), dtype=torch.uint8)
    save_file(
        {
            "layers.1.engram.embed.weight": w_fp8,
            "layers.1.engram.embed.scale": s_u8,
            "layers.0.ffn.experts.0.w1.weight": moe_w,
            "mtp.0.ffn.experts.0.w1.weight": mtp_w,
            "head.weight": dense_w,
        },
        str(src_dir / "model-00001.safetensors"),
    )
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "layers.1.engram.embed.weight": "model-00001.safetensors",
            "layers.1.engram.embed.scale": "model-00001.safetensors",
            "layers.0.ffn.experts.0.w1.weight": "model-00001.safetensors",
            "mtp.0.ffn.experts.0.w1.weight": "model-00001.safetensors",
            "head.weight": "model-00001.safetensors",
        }
    }))

    out_dir = tmp_path / "out"
    mpath = pack_engram_nvme(src_dir, out_dir, chunk_rows=64)
    manifest = json.loads(mpath.read_text())
    assert manifest["layers"]["1"]["num_embeddings"] == num_rows

    prune_non_moe_checkpoint(src_dir, out_dir)
    pruned_idx = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert "head.weight" in pruned_idx
    assert "mtp.0.ffn.experts.0.w1.weight" in pruned_idx
    assert "layers.0.ffn.experts.0.w1.weight" not in pruned_idx
    assert "layers.1.engram.embed.weight" not in pruned_idx

    store = DiskEngramStore(out_dir / "engram_layer_01.bin", num_embeddings=num_rows, dim=dim, cache_mb=1, io_qd=4)
    try:
        q_ids = np.array([0, 5, 255, 5, -1, 999999], dtype=np.int64)
        buf = np.empty((len(q_ids), rb), dtype=np.uint8)
        m1 = store.fetch_packed(q_ids, buf)
        assert m1 == 3  # 0, 5, 255
        # Second query should be 100% cache hit!
        buf2 = np.empty_like(buf)
        m2 = store.fetch_packed(q_ids, buf2)
        assert m2 == 0
        np.testing.assert_array_equal(buf, buf2)
        np.testing.assert_array_equal(buf[0, :dim], w_raw[0])
        np.testing.assert_array_equal(buf[0, dim:], s_raw[0])
        assert np.all(buf[4] == 0) and np.all(buf[5] == 0)

        # Bit-exact dequant check on CPU/GPU
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dq = dequant_engram_packed_rows_gpu(torch.from_numpy(buf[:3]).to(dev), dim=dim, block_size=bs).float().cpu()
        ref_w = torch.from_numpy(w_raw[[0, 5, 255]]).view(torch.float8_e4m3fn).float().reshape(3, n_sc, bs)
        ref_s = torch.pow(2.0, torch.from_numpy(s_raw[[0, 5, 255]]).float() - 127.0).reshape(3, n_sc, 1)
        ref_bf16 = (ref_w * ref_s).reshape(3, dim).to(torch.bfloat16).float()
        assert torch.equal(dq, ref_bf16)
    finally:
        store.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_sqrtsoftplus_routing_matches_reference():
    dev = torch.device("cuda")
    torch.manual_seed(123)
    T, E, top_k = 8, 384, 6
    logits = torch.randn((T, E), device=dev, dtype=torch.float32) * 3.0
    bias = torch.randn((E,), device=dev, dtype=torch.float32) * 0.25
    scale = 1.5

    # 1) All resident
    e_to_loc = torch.arange(E, device=dev, dtype=torch.int32)
    flags = torch.zeros((E,), device=dev, dtype=torch.int32)
    mass = torch.zeros((E,), device=dev, dtype=torch.int32)

    w_cu, id_cu = fused_route_resident_cuda(
        logits, e_to_loc,
        scoring_func="sqrtsoftplus", bias=bias, renormalize=True, scale=scale,
        top_k=top_k, flags_gpu=flags, mass_gpu=mass, miss_thr=0.15,
    )
    assert w_cu is not None

    scores = F.softplus(logits).sqrt()
    _, id_ref = torch.topk(scores + bias.unsqueeze(0), k=top_k, dim=-1)
    w_ref = scores.gather(1, id_ref)
    w_ref = (w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * scale

    for t in range(T):
        assert set(id_cu[t].tolist()) == set(id_ref[t].tolist())
        # Compare weights ordered by expert ID
        m_cu = dict(zip(id_cu[t].tolist(), w_cu[t].tolist()))
        m_ref = dict(zip(id_ref[t].tolist(), w_ref[t].tolist()))
        for eid, rv in m_ref.items():
            assert abs(m_cu[eid] - rv) < 1e-4

    # 2) Half resident -> reroute must pick ONLY resident experts and flag missed hot ones!
    e_to_loc_half = torch.where(torch.arange(E, device=dev) < E // 2, torch.arange(E, device=dev, dtype=torch.int32), -1)
    flags.zero_()
    mass.zero_()
    w_r, id_r = fused_route_resident_cuda(
        logits, e_to_loc_half,
        scoring_func="sqrtsoftplus", bias=bias, renormalize=True, scale=scale,
        top_k=top_k, flags_gpu=flags, mass_gpu=mass, miss_thr=0.01,
    )
    assert (id_r < E // 2).all()
    assert torch.allclose(w_r.sum(dim=-1), torch.full((T,), scale, device=dev), atol=1e-4)
    assert int(flags[E // 2 :].sum().item()) > 0

    # 3) Also check reroute_to_resident Triton/PyTorch path
    w_t, id_t = reroute_to_resident(
        logits, w_ref, id_ref.to(torch.int32), e_to_loc_half,
        scoring_func="sqrtsoftplus", bias=bias, renormalize=True, scale=scale, top_k=top_k,
    )
    assert (id_t < E // 2).all()
    for t in range(T):
        assert set(id_t[t].tolist()) == set(id_r[t].tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_lmhead_2stage_and_fp8_quant_k5120():
    from lex4.engine.blackwell_mma import get_blackwell_mma_ext
    from lex4.engine.w8a16_dense import (
        quantize_weight_2bit_screen,
        quantize_weight_per_channel_i8,
        w8a16_linear,
    )

    dev = torch.device("cuda")
    torch.manual_seed(7)
    M, V, K = 4, 16384, 5120
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.2
    w = torch.randn((V, K), device=dev, dtype=torch.bfloat16) * 0.1
    # Inject clear top-8 winners across distinct 256-row blocks for every row m
    for m in range(M):
        for r in range(8):
            w[m * 3500 + r * 317] = x[m] * (0.45 - 0.03 * r)

    w_i8, w_sc = quantize_weight_per_channel_i8(w)
    w_q2, w_q2_sc = quantize_weight_2bit_screen(w)

    y_exact = w8a16_linear(x, w_i8, w_sc, gemv_max_m=8)
    y_2s = w8a16_linear(x, w_i8, w_sc, w_q2=w_q2, w_q2_sc=w_q2_sc, lm2_max_m=16, lm2_k_rescore=160)

    top_e = torch.topk(y_exact.float(), k=8, dim=-1).indices
    top_2 = torch.topk(y_2s.float(), k=8, dim=-1).indices
    assert torch.equal(top_e, top_2)
    # Top-8 values must be bit-exact
    assert torch.equal(y_exact.gather(1, top_e), y_2s.gather(1, top_e))

    # Test 1-pass FP8 row quant at K=5120
    ext = get_blackwell_mma_ext()
    x_fp8 = torch.empty((M, K), device=dev, dtype=torch.float8_e4m3fn)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    ext.v44_quant_bf16_to_fp8_row(x, x_fp8, x_sc)
    x_rec = x_fp8.float() * x_sc.unsqueeze(1)
    rel = (x_rec - x.float()).norm() / x.float().norm()
    assert float(rel.item()) < 0.04


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_dsv41_shape_trellis_v3_and_odirect_pager(tmp_path: Path):
    """End-to-end DeepSeek-V4.1 geometry (H=5120, I=2304, swiglu_limit=10.0) encode + O_DIRECT pager."""
    from lex4.engine.codebooks import build_trellis_v3_lut, ldlq_quantize_trellis_v3, make_hadamard_128
    from lex4.engine.encoder import apply_rht128, make_layer_signs
    from lex4.engine.runtime import LexiconV4MoELayer, LexiconV4Workspace

    dev = torch.device("cuda")
    E, H, I, top_k = 24, 5120, 2304, 6
    fc1_n = 2 * I
    g_u16, g_f32 = build_trellis_v3_lut(dev)
    g_u16_np = g_u16.cpu().numpy()
    cbs_blob = {tid: (g_u16_np, 1.0) for tid in range(7)}
    H128 = make_hadamard_128(dev, torch.float32)
    s_in, s_mid = make_layer_signs(1, H, I, dev)

    torch.manual_seed(99)
    # Mix hot T3 (3.5 bpw) + cold T0 (2.0 bpw) experts -> non-4096-aligned raw lengths!
    tiers = [3 if e < 8 else 0 for e in range(E)]
    expert_blobs = []
    gate_ref, up_ref, down_ref = [], [], []
    for e in range(E):
        t = tiers[e]
        wg = torch.randn((I, H), device=dev, dtype=torch.float32) * 0.02
        wu = torch.randn((I, H), device=dev, dtype=torch.float32) * 0.02
        wd = torch.randn((H, I), device=dev, dtype=torch.float32) * 0.02
        if e < 6:
            gate_ref.append(wg.cpu())
            up_ref.append(wu.cpu())
            down_ref.append(wd.cpu())
        W1 = apply_rht128(torch.cat([wg, wu], dim=0), H128, s_in)
        _, p0_1, sc1 = ldlq_quantize_trellis_v3(W1, t, g_f32)
        b1 = serialize_matrix_payload(fc1_n, H, t, p0_1.cpu().numpy(), None, None, sc1.cpu().numpy(), group_size=0, scale_bytes=2, codec="trellis_l14_v3")
        W2 = apply_rht128(wd, H128, s_mid)
        _, p0_2, sc2 = ldlq_quantize_trellis_v3(W2, t, g_f32)
        b2 = serialize_matrix_payload(H, I, t, p0_2.cpu().numpy(), None, None, sc2.cpu().numpy(), group_size=0, scale_bytes=2, codec="trellis_l14_v3")
        assert len(b1 + b2) % 4096 != 0  # Verify we actually test the O_DIRECT padding fix!
        expert_blobs.append((t, t, b1 + b2))

    fpath = tmp_path / "lex4-layer-00001.lex4"
    write_v4_layer(
        str(fpath),
        model_arch="deepseek_v41_text",
        layer_index=1,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=top_k,
        activation="silu",
        swiglu_limit=10.0,
        gated=True,
        group_size=0,
        scale_dtype="float16",
        s_in=s_in.cpu().numpy().astype(np.int8),
        s_mid=s_mid.cpu().numpy().astype(np.int8),
        codebooks_blob=cbs_blob,
        expert_blobs=expert_blobs,
        codec="trellis_l14_v3",
    )

    ws = LexiconV4Workspace(H, I, E, top_k, dev, gated=True, init_max_tokens=64)
    # 1) Unpaged runtime SNR check
    rt_full = LexiconV4MoELayer.from_file(fpath, dev, tp_size=1, tp_rank=0, keep_fraction=1.0)
    x = torch.randn((4, H), device=dev, dtype=torch.bfloat16)
    ids = torch.arange(top_k, device=dev, dtype=torch.int32).unsqueeze(0).expand(4, top_k).contiguous()
    w = torch.full((4, top_k), 1.5 / top_k, device=dev, dtype=torch.float32)
    y_full = torch.empty_like(x)
    rt_full.forward(x, ids, w, y_full, ws)
    y_ref = torch.zeros((4, H), device=dev, dtype=torch.float32)
    for ki in range(top_k):
        g = (x.float() @ gate_ref[ki].to(dev).t()).clamp(max=10.0)
        u = (x.float() @ up_ref[ki].to(dev).t()).clamp(min=-10.0, max=10.0)
        y_ref += (1.5 / top_k) * ((F.silu(g) * u) @ down_ref[ki].to(dev).t())
    cos = F.cosine_similarity(y_full.float(), y_ref, dim=-1).mean().item()
    assert cos > 0.98, f"Expected cos > 0.98 for T3 trellis_v3 H=5120,I=2304, got {cos:.4f}"

    # 2) Paged O_DIRECT + QD=6 V4GlobalPager exact-fetch check against unpaged!
    rt_paged = LexiconV4MoELayer.from_file(fpath, dev, tp_size=1, tp_rank=0, keep_fraction=0.5)
    assert rt_paged.pager is not None
    gp = V4GlobalPager(dev)
    gp.register_layer(rt_paged.pager)
    gp.finalize_flag_buffers()
    gp.start()
    try:
        gp.set_step_mode("exact", record_step=False)
        # Pick 6 cold experts that are NOT initially resident -> triggers O_DIRECT sync fetch!
        cold_ids = [e for e in range(E) if not rt_paged.pager.alloc.is_resident(e)][:top_k]
        assert len(cold_ids) == top_k
        ids_cold = torch.tensor(cold_ids, device=dev, dtype=torch.int32).unsqueeze(0).expand(4, top_k).contiguous()
        y_exp = torch.empty_like(x)
        rt_full.forward(x, ids_cold, w, y_exp, ws)
        rt_paged.pager.prepare_decode_exact(ids_cold, w)
        y_pg = torch.empty_like(x)
        rt_paged.forward(x, ids_cold, w, y_pg, ws)
        torch.cuda.synchronize(dev)
        max_diff = (y_pg.float() - y_exp.float()).abs().max().item()
        assert max_diff < 1e-3, f"O_DIRECT paged exact mismatch vs unpaged: max_diff={max_diff}"
    finally:
        gp.stop()


def test_dsv41_reasoning_effort_normalization():
    from lex4.engine.v502_hooks import _normalize_dsv41_chat_kwargs

    # low / minimal / none without explicit enable_thinking -> chat mode (enable_thinking=False)
    for eff in ("none", "minimal", "low", "LOW"):
        got = _normalize_dsv41_chat_kwargs(
            {"reasoning_effort": eff, "enable_thinking": True},
            user_kwargs=None,
            low_is_chat=True,
        )
        assert got["enable_thinking"] is False
        assert got["reasoning_effort"] == eff.lower()

    # Proxy-injected chat_template_kwargs.reasoning_effort="low" (no enable_thinking) -> chat mode
    got_proxy = _normalize_dsv41_chat_kwargs(
        {"reasoning_effort": "low", "clear_thinking": False},
        user_kwargs={"reasoning_effort": "low", "clear_thinking": False},
        low_is_chat=True,
    )
    assert got_proxy["enable_thinking"] is False

    # medium / high / xhigh / max stay in thinking mode
    for eff in ("medium", "high", "xhigh", "max"):
        got = _normalize_dsv41_chat_kwargs(
            {"reasoning_effort": eff, "enable_thinking": True},
            user_kwargs=None,
            low_is_chat=True,
        )
        assert got["enable_thinking"] is True
        assert got["reasoning_effort"] == eff

    # Direct request omitting both reasoning_effort and enable_thinking stays untouched (stock thinking=True)
    got_default = _normalize_dsv41_chat_kwargs(
        {"add_generation_prompt": True},
        user_kwargs=None,
        low_is_chat=True,
    )
    assert "enable_thinking" not in got_default

    # Explicit caller enable_thinking=True overrides low->chat
    got_opt_in = _normalize_dsv41_chat_kwargs(
        {"reasoning_effort": "low", "enable_thinking": True},
        user_kwargs={"enable_thinking": True},
        low_is_chat=True,
    )
    assert got_opt_in["enable_thinking"] is True

    # Explicit caller thinking=False overrides vLLM's auto-injected enable_thinking=True
    got_opt_out = _normalize_dsv41_chat_kwargs(
        {"reasoning_effort": "high", "thinking": False, "enable_thinking": True},
        user_kwargs={"thinking": False},
        low_is_chat=True,
    )
    assert got_opt_out["enable_thinking"] is False

    # When low_is_chat=False, only "none" disables thinking
    got_low_think = _normalize_dsv41_chat_kwargs(
        {"reasoning_effort": "low", "enable_thinking": True},
        user_kwargs=None,
        low_is_chat=False,
    )
    assert got_low_think["enable_thinking"] is True
    got_none_off = _normalize_dsv41_chat_kwargs(
        {"reasoning_effort": "none", "enable_thinking": True},
        user_kwargs=None,
        low_is_chat=False,
    )
    assert got_none_off["enable_thinking"] is False


def test_dsv41_chat_sampling_defaults():
    from lex4.engine.v502_hooks import (
        _apply_dsv41_chat_sampling_defaults,
        _is_dsv41_chat_request,
        _parse_opt_float,
    )

    assert _is_dsv41_chat_request("low", None, low_is_chat=True) is True
    assert _is_dsv41_chat_request("minimal", None, low_is_chat=True) is True
    assert _is_dsv41_chat_request(None, {"reasoning_effort": "low"}, low_is_chat=True) is True
    assert _is_dsv41_chat_request("high", {"enable_thinking": False}, low_is_chat=True) is True
    assert _is_dsv41_chat_request("low", {"enable_thinking": True}, low_is_chat=True) is False
    assert _is_dsv41_chat_request("medium", None, low_is_chat=True) is False
    assert _is_dsv41_chat_request("high", None, low_is_chat=True) is False
    assert _is_dsv41_chat_request(None, None, low_is_chat=True) is False
    assert _is_dsv41_chat_request("low", None, low_is_chat=False) is False

    # Fills unset or unclipped 1.0 server defaults, preserves non-1.0 server overrides
    assert _apply_dsv41_chat_sampling_defaults({}, chat_temp=0.4, chat_top_p=0.95) == {
        "temperature": 0.4,
        "top_p": 0.95,
    }
    assert _apply_dsv41_chat_sampling_defaults(
        {"temperature": 1.0, "top_p": 1.0}, chat_temp=0.4, chat_top_p=0.95
    ) == {"temperature": 0.4, "top_p": 0.95}
    assert _apply_dsv41_chat_sampling_defaults(
        {"temperature": 0.2, "top_p": 0.9}, chat_temp=0.4, chat_top_p=0.95
    ) == {"temperature": 0.2, "top_p": 0.9}

    assert _parse_opt_float("0.4", lo=0.0, hi=2.0) == 0.4
    assert _parse_opt_float("0.0", lo=0.0, hi=2.0) == 0.0
    assert _parse_opt_float("off", lo=0.0, hi=2.0) is None
    assert _parse_opt_float("-1", lo=0.0, hi=2.0) is None


def test_dsv41_thinking_token_budget_resolution():
    from lex4.engine.v502_hooks import _resolve_dsv41_thinking_cap

    caps = {"minimal": 96, "low": 192, "medium": 512}
    # Native capped thinking mode (low_is_chat=False)
    assert _resolve_dsv41_thinking_cap("minimal", None, low_is_chat=False, think_caps=caps) == 96
    assert _resolve_dsv41_thinking_cap("low", None, low_is_chat=False, think_caps=caps) == 192
    assert _resolve_dsv41_thinking_cap(None, {"reasoning_effort": "low"}, low_is_chat=False, think_caps=caps) == 192
    assert _resolve_dsv41_thinking_cap("medium", None, low_is_chat=False, think_caps=caps) == 512
    # High / max / omitted / none / explicit enable_thinking=False stay uncapped (None)
    assert _resolve_dsv41_thinking_cap("high", None, low_is_chat=False, think_caps=caps) is None
    assert _resolve_dsv41_thinking_cap("max", None, low_is_chat=False, think_caps=caps) is None
    assert _resolve_dsv41_thinking_cap(None, None, low_is_chat=False, think_caps=caps) is None
    assert _resolve_dsv41_thinking_cap("none", None, low_is_chat=False, think_caps=caps) is None
    assert _resolve_dsv41_thinking_cap("low", {"enable_thinking": False}, low_is_chat=False, think_caps=caps) is None
    # Explicit enable_thinking=True + low still respects the low cap
    assert _resolve_dsv41_thinking_cap("low", {"enable_thinking": True}, low_is_chat=False, think_caps=caps) == 192
    # When low_is_chat=True, low enters chat mode -> no thinking cap needed
    assert _resolve_dsv41_thinking_cap("low", None, low_is_chat=True, think_caps=caps) is None



