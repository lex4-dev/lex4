"""End-to-end GPU verification for Lexicon v4: .lex4 pack/load, TP=1/2 parity, CUDA Graph capture/replay, & speed."""
from __future__ import annotations

import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from lex4.engine.codebooks import SymVQCodec, ldlq_quantize_matrix, make_hadamard_128
from lex4.engine.format import serialize_matrix_payload, write_v4_layer
from lex4.engine.kernels import (
    pack_sym2d_8,
    pack_sym4d_10,
    pack_sym4d_12,
    pack_sym4d_14,
    pack_sym8d_16,
    reference_dequant_sym2d_8,
    reference_dequant_sym4d_10,
    reference_dequant_sym4d_12,
    reference_dequant_sym4d_14,
    reference_dequant_sym8d_16,
)
from lex4.engine.runtime import LexiconV4MoELayer, LexiconV4Workspace


def _pack_tier(tid: int, idx: torch.Tensor, sgn: torch.Tensor):
    if tid == 0:
        return pack_sym8d_16(idx, sgn), None, None
    if tid == 1:
        p0, p1 = pack_sym4d_10(idx, sgn)
        return p0, p1, None
    if tid == 2:
        p0, p1 = pack_sym4d_12(idx, sgn)
        return p0, p1, None
    if tid == 3:
        return pack_sym4d_14(idx, sgn)
    if tid == 4:
        return pack_sym2d_8(idx, sgn), None, None
    raise ValueError(tid)


def _ref_deq(tid: int, p0, p1, p2, sc, cb_u8, cb_sc):
    if tid == 0:
        return reference_dequant_sym8d_16(p0, sc, cb_u8, cb_sc)
    if tid == 1:
        return reference_dequant_sym4d_10(p0, p1, sc, cb_u8, cb_sc)
    if tid == 2:
        return reference_dequant_sym4d_12(p0, p1, sc, cb_u8, cb_sc)
    if tid == 3:
        return reference_dequant_sym4d_14(p0, p1, p2, sc, cb_u8, cb_sc)
    return reference_dequant_sym2d_8(p0, sc, cb_u8, cb_sc)


@torch.inference_mode()
def main():
    dev = torch.device("cuda:0")
    codecs = {
        0: SymVQCodec(8, 512, full_sign=False, fp8_lut=True, device=dev),
        1: SymVQCodec(4, 64, full_sign=True, fp8_lut=True, device=dev),
        2: SymVQCodec(4, 256, full_sign=True, fp8_lut=True, device=dev),
        3: SymVQCodec(4, 1024, full_sign=True, fp8_lut=True, device=dev),
        4: SymVQCodec(2, 64, full_sign=True, fp8_lut=True, device=dev),
    }

    print("=== 1. BIT-EXACT LDLQ -> PACK -> .lex4 -> RUNTIME -> TP=1/TP=2 + CUDA GRAPH TEST ===", flush=True)
    E, H, I, top_k = 16, 512, 256, 4
    H128 = make_hadamard_128(dev, torch.float32)
    g = torch.Generator(device=dev).manual_seed(77)
    s_in = (torch.randint(0, 2, (H,), generator=g, device=dev) * 2 - 1).float()
    s_mid = (torch.randint(0, 2, (I,), generator=g, device=dev) * 2 - 1).float()
    H_in = torch.eye(H, device=dev)
    H_mid = torch.eye(I, device=dev)

    ref_fc1, ref_fc2, blobs = [], [], []
    for e in range(E):
        t1 = e % 5
        t2 = (e + 2) % 5  # Deliberate matrix-split (tier_fc1 != tier_fc2)!
        c1, c2 = codecs[t1], codecs[t2]
        W1 = torch.randn((2 * I, H), generator=g, device=dev) * 0.03
        W2 = torch.randn((H, I), generator=g, device=dev) * 0.03
        Q1, _, idx1, sgn1, sc1 = ldlq_quantize_matrix(
            W1, None, c1.encode_decode_full, vec_dim=c1.dim, ldlq_block=max(4, c1.dim),
            group_size=H, scale_dtype="fp16", refit_H=H_in, return_codes=True,
        )
        Q2, _, idx2, sgn2, sc2 = ldlq_quantize_matrix(
            W2, None, c2.encode_decode_full, vec_dim=c2.dim, ldlq_block=max(4, c2.dim),
            group_size=I, scale_dtype="fp16", refit_H=H_mid, return_codes=True,
        )
        p0_1, p1_1, p2_1 = _pack_tier(t1, idx1, sgn1)
        p0_2, p1_2, p2_2 = _pack_tier(t2, idx2, sgn2)
        # Verify bit-exact pack/dequant identity against Q1, Q2!
        Q1_chk = _ref_deq(t1, p0_1, p1_1, p2_1, sc1, c1.cb_u8, c1.cb_scale)
        Q2_chk = _ref_deq(t2, p0_2, p1_2, p2_2, sc2, c2.cb_u8, c2.cb_scale)
        assert torch.allclose(Q1, Q1_chk, atol=1e-5, rtol=1e-4), f"Pack mismatch fc1 tier {t1}"
        assert torch.allclose(Q2, Q2_chk, atol=1e-5, rtol=1e-4), f"Pack mismatch fc2 tier {t2}"
        ref_fc1.append(Q1)
        ref_fc2.append(Q2)
        b1 = serialize_matrix_payload(2 * I, H, t1, p0_1, p1_1, p2_1, sc1, group_size=0, scale_bytes=2)
        b2 = serialize_matrix_payload(H, I, t2, p0_2, p1_2, p2_2, sc2, group_size=0, scale_bytes=2)
        blobs.append((t1, t2, b1 + b2))

    cbs_blob = {tid: (c.cb_u8.cpu().numpy(), c.cb_scale) for tid, c in codecs.items()}
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "test_layer.lex4")
        write_v4_layer(
            p, model_arch="universal_test", layer_index=23, hidden_size=H, intermediate_size=I,
            num_experts=E, top_k=top_k, swiglu_limit=10.0, gated=True, group_size=0, scale_dtype="float16",
            s_in=s_in.cpu().numpy().astype(np.int8), s_mid=s_mid.cpu().numpy().astype(np.int8),
            codebooks_blob=cbs_blob, expert_blobs=blobs,
        )
        layer_tp1 = LexiconV4MoELayer.from_file(p, dev, tp_size=1, tp_rank=0)
        layer_tp2_0 = LexiconV4MoELayer.from_file(p, dev, tp_size=2, tp_rank=0)
        layer_tp2_1 = LexiconV4MoELayer.from_file(p, dev, tp_size=2, tp_rank=1)

    ws1 = LexiconV4Workspace(H, I, E, top_k, dev)
    ws2 = LexiconV4Workspace(H, I // 2, E, top_k, dev)

    def ref_moe(x, ids, w):
        T = x.shape[0]
        xr = ((x.float() * s_in).reshape(-1, 128) @ H128).reshape(T, H)
        out = torch.zeros((T, H), dtype=torch.float32, device=dev)
        for t in range(T):
            for k in range(top_k):
                e = int(ids[t, k].item())
                fc1 = F.linear(xr[t:t + 1], ref_fc1[e])
                g_v = fc1[:, :I].clamp(max=10.0)
                u_v = fc1[:, I:].clamp(-10.0, 10.0)
                mid = (F.silu(g_v) * u_v).to(torch.bfloat16).float()
                mid_r = ((mid * s_mid).reshape(-1, 128) @ H128).reshape(1, I)
                y = F.linear(mid_r, ref_fc2[e]) * float(w[t, k].item())
                out[t:t + 1] += y
        return out

    for T in (1, 2, 3, 4, 5, 8, 16, 64, 160):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5
        ids = torch.randint(0, E, (T, top_k), dtype=torch.int32, device=dev)
        w = torch.rand((T, top_k), dtype=torch.float32, device=dev) + 0.1
        y_ref = ref_moe(x, ids, w)
        y1 = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        layer_tp1.forward(x, ids, w, y1, ws1)
        y2a = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        y2b = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        layer_tp2_0.forward(x, ids, w, y2a, ws2)
        layer_tp2_1.forward(x, ids, w, y2b, ws2)
        y2 = y2a.float() + y2b.float()
        err1 = (y1.float() - y_ref).norm().item() / y_ref.norm().item()
        err2 = (y2 - y_ref).norm().item() / y_ref.norm().item()
        print(f"  T={T:3d}: TP=1 RelL2={100*err1:5.3f}% | TP=2 RelL2={100*err2:5.3f}%", flush=True)
        lim = 0.015 if T <= 4 else 0.060
        assert err1 < lim and err2 < lim, f"Parity failed at T={T}: err1={err1}, err2={err2}"

    # Verify REAL PyTorch CUDA Graph capture & replay (T=1, 3, 8, 16)!
    print("\n=== 2. REAL CUDA GRAPH CAPTURE & REPLAY TEST (T=1, 3, 8, 16) ===", flush=True)
    for T in (1, 3, 8, 16):
        x_s = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5
        ids_s = torch.randint(0, E, (T, top_k), dtype=torch.int32, device=dev)
        w_s = torch.rand((T, top_k), dtype=torch.float32, device=dev) + 0.1
        out_s = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        # Warmup outside capture
        for _ in range(3):
            layer_tp1.forward(x_s, ids_s, w_s, out_s, ws1)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            layer_tp1.forward(x_s, ids_s, w_s, out_s, ws1)
        # Replay with completely NEW inputs & NEW expert routes!
        x_new = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.5
        ids_new = torch.randint(0, E, (T, top_k), dtype=torch.int32, device=dev)
        w_new = torch.rand((T, top_k), dtype=torch.float32, device=dev) + 0.1
        x_s.copy_(x_new); ids_s.copy_(ids_new); w_s.copy_(w_new)
        cg.replay()
        torch.cuda.synchronize()
        y_eager = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        layer_tp1.forward(x_new, ids_new, w_new, y_eager, ws1)
        diff = (out_s.float() - y_eager.float()).norm().item() / y_eager.float().norm().item()
        print(f"  CUDA Graph T={T:2d}: Replay vs Eager RelL2={100*diff:.5f}% [PASS]", flush=True)
        assert diff < 0.01, f"CUDA Graph replay mismatch at T={T}: {diff}"

    print("\n=== 3. FULL 288-EXPERT ZERO-SYNC RUNTIME SPEED (Unified CUDA Decode GEMV + GPU Task Builder MMA) ===", flush=True)
    # Build synthetic 288-expert 5-tier layer matching ~2.60 bpw (105x 2.0, 55x 2.5, 58x 3.0, 42x 3.5, 28x 4.0)
    E2, H2, I2, K2 = 288, 4096, 2048, 8
    cnts = [105, 55, 58, 42, 28]
    et, el = [], []
    for tid, cnt in enumerate(cnts):
        for loc in range(cnt):
            et.append(tid); el.append(loc)
    dummy = torch.zeros((1,), dtype=torch.int32, device=dev)
    from lex4.engine.runtime import _alloc_tier_pool
    fc1_p0, fc1_p1, fc1_p2, fc1_sc = [], [], [], []
    fc2_p0, fc2_p1, fc2_p2, fc2_sc = [], [], [], []
    for tid, cnt in enumerate(cnts):
        a0, a1, a2, asc = _alloc_tier_pool(cnt, H2, 2 * I2, tid, dev, dummy)
        b0, b1, b2, bsc = _alloc_tier_pool(cnt, I2, H2, tid, dev, dummy)
        asc.fill_(0.02); bsc.fill_(0.02)
        fc1_p0.append(a0); fc1_p1.append(a1); fc1_p2.append(a2); fc1_sc.append(asc)
        fc2_p0.append(b0); fc2_p1.append(b1); fc2_p2.append(b2); fc2_sc.append(bsc)
    cb_mma = [
        codecs[0].cb_u8.view(torch.int32).reshape(-1).contiguous(),
        codecs[1].cb_u8.view(torch.int32).squeeze(-1).contiguous(),
        codecs[2].cb_u8.view(torch.int32).squeeze(-1).contiguous(),
        codecs[3].cb_u8.view(torch.int32).squeeze(-1).contiguous(),
        codecs[4].cb_u8.view(-1).view(torch.int32).contiguous(),
    ]
    cb_sc = [codecs[t].cb_scale for t in range(5)]
    et_t = torch.tensor(et, dtype=torch.int32, device=dev)
    el_t = torch.tensor(el, dtype=torch.int32, device=dev)
    layer288 = LexiconV4MoELayer(
        layer_index=23, hidden_size=H2, local_intermediate_size=I2, num_experts=E2, top_k=K2,
        gated=True, swiglu_limit=10.0,
        s_in=torch.ones(H2, dtype=torch.bfloat16, device=dev),
        s_mid=torch.ones(I2, dtype=torch.bfloat16, device=dev),
        cb_mma=cb_mma, cb_scales=cb_sc,
        e_to_tier_fc1=et_t, e_to_loc_fc1=el_t, e_to_tier_fc2=et_t, e_to_loc_fc2=el_t,
        counts_fc1=cnts, counts_fc2=cnts,
        fc1_p0=fc1_p0, fc1_p1=fc1_p1, fc1_p2=fc1_p2, fc1_sc=fc1_sc,
        fc2_p0=fc2_p0, fc2_p1=fc2_p1, fc2_p2=fc2_p2, fc2_sc=fc2_sc,
        device=dev,
    )
    ws288 = LexiconV4Workspace(H2, I2, E2, K2, dev, init_max_tokens=256)
    import json
    import os
    cap_path = os.environ.get("LEX4_CAPTURE_PT", "")
    if cap_path and os.path.exists(cap_path):
        cap = torch.load(cap_path, map_location="cpu", weights_only=False)
        x_all = cap["x"].to(dev, dtype=torch.bfloat16)
        _, ids_all = torch.topk(torch.sigmoid(cap["logits"].float()), k=8, dim=-1)
        ids_all = ids_all.to(dev, dtype=torch.int32)
    else:
        x_all = torch.randn((4096, H2), device=dev, dtype=torch.bfloat16)
        ids_all = torch.randint(0, E2, (4096, 8), device=dev, dtype=torch.int32)
    w_all = torch.full((len(x_all), 8), 2.5 / 8.0, dtype=torch.float32, device=dev)
    audit_path = os.environ.get("LEX4_BASELINE_AUDIT_JSON", "")
    b12x_ref = (
        json.load(open(audit_path))["layers"]["23"]["b12x_speed"]
        if audit_path and os.path.exists(audit_path)
        else {}
    )

    for T in (1, 3, 6, 8, 16, 128, 512, 1024, 2048, 4096):
        xt, it, wt = x_all[:T], ids_all[:T], w_all[:T]
        oy = torch.empty((T, H2), dtype=torch.bfloat16, device=dev)
        # Warmup
        for _ in range(4):
            layer288.forward(xt, it, wt, oy, ws288)
        torch.cuda.synchronize()
        times = []
        iters = 30 if T <= 16 else (12 if T <= 1024 else 8)
        for _ in range(iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); layer288.forward(xt, it, wt, oy, ws288); e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1000.0)
        med = float(np.median(times))
        c_us = b12x_ref.get(str(T), {}).get("med_us")
        sp = f"{c_us/med:.2f}x vs b12x ({c_us:.0f}us)" if c_us else "n/a"
        print(f"  T={T:4d}: zero-sync v4={med:8.1f}us | {sp}", flush=True)


if __name__ == "__main__":
    main()
