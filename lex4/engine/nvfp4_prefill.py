"""Dual-Resident SM120/SM121 NVFP4 W4A4 Prefill Shadow Plane ("Mullet Quantization") for Lex4.

Trellis-L14 v3 weights saturate LPDDR5x/HBM bandwidth (98-99% roofline) during memory-bound decode
(T <= 64), while Blackwell SM120/SM121 native NVFP4 W4A4 Tensor Cores deliver 400 TFLOPS (~2.0x
faster than Trellis FP8 MMA at T = 8192) during compute-bound prefill.

When enabled (`LEX4_NVFP4_PREFILL_SHADOW=1`) on resident Trellis-v3 checkpoints with sufficient
free memory headroom, each MoE layer transcodes its `.lex4` routed experts directly on GPU at boot
into canonical 128x4-swizzled NVFP4 (`[E, N, K//2]` E2M1 + `[E, N, K//16]` E4M3 + `[E]` FP32 scale)
— zero extra disk files required — and dispatches prefill chunks (`T >= LEX4_NVFP4_PREFILL_MIN_T`,
default `1024`) through FlashInfer's SM12x `run_moe_w4a4` grouped GEMM while keeping 100% of decode
(`T <= 64`) on exact Trellis-L14 v3 FP32-LUT kernels.
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from .codebooks import TRELLIS_V3_ADD, TRELLIS_V3_MULT, make_hadamard_128

_SHARED_WORKSPACES: dict[tuple[Any, ...], list[torch.Tensor]] = {}
_LAST_DYN_WS: dict[tuple[Any, ...], tuple[int, list[torch.Tensor]]] = {}
_BF16_INDEX_CACHE: dict[str, dict[str, str] | None] = {}
_BF16_SHADOW_LOGGED: set[str] = set()
_BF16_PREFETCH_POOL: ThreadPoolExecutor | None = None
_BF16_PREFETCH_FUTS: dict[tuple[str, int], Future] = {}


def _load_bf16_weight_map(bf16_dir: Path) -> dict[str, str] | None:
    key = str(bf16_dir)
    if key in _BF16_INDEX_CACHE:
        return _BF16_INDEX_CACHE[key]
    idx_p = bf16_dir / "model.safetensors.index.json"
    if not idx_p.is_file():
        _BF16_INDEX_CACHE[key] = None
        return None
    try:
        wm = json.loads(idx_p.read_text()).get("weight_map")
        _BF16_INDEX_CACHE[key] = wm if isinstance(wm, dict) else None
    except Exception:
        _BF16_INDEX_CACHE[key] = None
    return _BF16_INDEX_CACHE[key]


@torch.no_grad()
def _quantize_bf16_3d_to_nvfp4(
    w_bf16_3d: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a `[E, N, K]` BF16 expert tensor directly into canonical 128x4-swizzled NVFP4."""
    import flashinfer

    E, N, K_dim = int(w_bf16_3d.shape[0]), int(w_bf16_3d.shape[1]), int(w_bf16_3d.shape[2])
    w_q = torch.empty((E, N, K_dim // 2), dtype=torch.uint8, device=device)
    w_sf = torch.empty((E, N, K_dim // 16), dtype=torch.uint8, device=device)
    w_gs_inv = torch.empty((E,), dtype=torch.float32, device=device)

    chunk = 64
    for off in range(0, E, chunk):
        end = min(E, off + chunk)
        w_c = w_bf16_3d[off:end].to(device=device, dtype=torch.bfloat16, non_blocking=True).contiguous()
        amax = w_c.abs().amax(dim=(1, 2)).float().clamp_min(1e-8)
        gscales = (448.0 * 6.0) / amax
        for j in range(end - off):
            ei = off + j
            qe, sfe_sw = flashinfer.fp4_quantize(
                w_c[j],
                global_scale=gscales[j : j + 1],
                sf_vec_size=16,
                sf_use_ue8m0=False,
                is_sf_swizzled_layout=True,
            )
            w_q[ei] = qe
            w_sf[ei] = sfe_sw.view(N, K_dim // 16)
            w_gs_inv[ei] = 1.0 / gscales[j]
    return w_q, w_sf.view(torch.float8_e4m3fn), w_gs_inv


def _read_bf16_layer_cpu(
    src_dir: Path, wm: dict[str, str], L: int, E: int, H: int, fc1_n: int, I: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    gu_candidates = (
        f"model.language_model.layers.{L}.mlp.experts.gate_up_proj",
        f"model.layers.{L}.mlp.experts.gate_up_proj",
    )
    dn_candidates = (
        f"model.language_model.layers.{L}.mlp.experts.down_proj",
        f"model.layers.{L}.mlp.experts.down_proj",
    )
    gu_key = next((k for k in gu_candidates if k in wm), None)
    dn_key = next((k for k in dn_candidates if k in wm), None)
    if gu_key is None or dn_key is None:
        return None
    gu_path = src_dir / wm[gu_key]
    dn_path = src_dir / wm[dn_key]
    if not (gu_path.exists() and dn_path.exists()):
        return None

    from safetensors import safe_open

    with safe_open(str(gu_path), framework="pt", device="cpu") as sf:
        w13_bf16 = sf.get_tensor(gu_key)
    if w13_bf16.ndim != 3 or w13_bf16.dtype != torch.bfloat16:
        return None
    if w13_bf16.shape == (E, H, fc1_n):
        w13_bf16 = w13_bf16.transpose(1, 2).contiguous()
    if w13_bf16.shape != (E, fc1_n, H):
        return None

    with safe_open(str(dn_path), framework="pt", device="cpu") as sf:
        w2_bf16 = sf.get_tensor(dn_key)
    if w2_bf16.ndim != 3 or w2_bf16.dtype != torch.bfloat16:
        return None
    if w2_bf16.shape == (E, I, H):
        w2_bf16 = w2_bf16.transpose(1, 2).contiguous()
    if w2_bf16.shape != (E, H, I):
        return None
    return w13_bf16, w2_bf16


def _try_quantize_nvfp4_from_bf16(
    rt_layer: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Quantize NVFP4 prefill shadow directly from BF16 safetensors (zero double quantization!)."""
    global _BF16_PREFETCH_POOL
    if os.environ.get("LEX4_NVFP4_PREFILL_FROM_BF16", "1") == "0":
        return None
    bf16_override = (os.environ.get("LEX4_NVFP4_SHADOW_BF16_DIR") or "").strip()
    src_dir = Path(bf16_override) if bf16_override else getattr(rt_layer, "model_dir", None)
    if src_dir is None:
        return None
    wm = _load_bf16_weight_map(src_dir)
    if not wm:
        return None

    L = int(rt_layer.layer_index)
    tag = str(src_dir)
    if _BF16_PREFETCH_POOL is None:
        _BF16_PREFETCH_POOL = ThreadPoolExecutor(max_workers=2)

    # Prefetch next 2 layers while GPU quantizes layer L (bounded <= 3.3 GB transient CPU RAM)
    for nxt in (L + 1, L + 2):
        key = (tag, nxt)
        if key not in _BF16_PREFETCH_FUTS:
            _BF16_PREFETCH_FUTS[key] = _BF16_PREFETCH_POOL.submit(
                _read_bf16_layer_cpu, src_dir, wm, nxt, rt_layer.E, rt_layer.H, rt_layer.fc1_n, rt_layer.I
            )

    fut = _BF16_PREFETCH_FUTS.pop((tag, L), None)
    pair = fut.result() if fut is not None else _read_bf16_layer_cpu(
        src_dir, wm, L, rt_layer.E, rt_layer.H, rt_layer.fc1_n, rt_layer.I
    )
    if pair is None:
        return None
    w13_bf16, w2_bf16 = pair

    dev = rt_layer.device
    w13, w13_sf, w13_gs = _quantize_bf16_3d_to_nvfp4(w13_bf16, dev)
    del w13_bf16
    w2, w2_sf, w2_gs = _quantize_bf16_3d_to_nvfp4(w2_bf16, dev)
    del w2_bf16

    if tag not in _BF16_SHADOW_LOGGED:
        _BF16_SHADOW_LOGGED.add(tag)
        print(f"[lexicon_v4] NVFP4 prefill shadow quantizing directly from BF16 source: {src_dir} (zero double-quant!)", flush=True)
    return w13, w13_sf, w13_gs, w2, w2_sf, w2_gs


def _get_shared_workspace(
    num_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    is_gated: bool,
    device: torch.device,
) -> list[torch.Tensor]:
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_nvfp4_w4a4

    t_int = int(num_tokens)
    base_key = (str(device), hidden_size, intermediate_size, num_experts, top_k, is_gated)
    # Keep common full-chunk sizes (e.g. 8192, 4096, 2048, 1024) permanently cached;
    # keep at most one dynamic tail-chunk workspace per geometry to bound memory.
    if t_int in (1024, 2048, 4096, 8192, 16384):
        key = (*base_key, t_int)
        ws = _SHARED_WORKSPACES.get(key)
        if ws is None:
            ws = moe_nvfp4_w4a4.allocate_workspace(
                t_int, hidden_size, intermediate_size, num_experts, top_k, is_gated, device
            )
            _SHARED_WORKSPACES[key] = ws
        return ws
    dyn = _LAST_DYN_WS.get(base_key)
    if dyn is not None and dyn[0] == t_int:
        return dyn[1]
    ws = moe_nvfp4_w4a4.allocate_workspace(
        t_int, hidden_size, intermediate_size, num_experts, top_k, is_gated, device
    )
    _LAST_DYN_WS[base_key] = (t_int, ws)
    return ws


@torch.no_grad()
def _dequant_trellis_v3_and_quantize_nvfp4(
    p0_list: list[torch.Tensor],
    sc_list: list[torch.Tensor],
    tier_map: torch.Tensor,
    loc_map: torch.Tensor,
    g_lut_f32: torch.Tensor,
    H128: torch.Tensor,
    signs_k: torch.Tensor,
    E: int,
    N: int,
    K_dim: int,
    device: torch.device,
    chunk_experts: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transcode all E Trellis-L14 v3 experts on GPU into canonical 128x4-swizzled NVFP4."""
    import flashinfer

    w_q = torch.empty((E, N, K_dim // 2), dtype=torch.uint8, device=device)
    w_sf = torch.empty((E, N, K_dim // 16), dtype=torch.uint8, device=device)
    w_gs_inv = torch.empty((E,), dtype=torch.float32, device=device)

    g_lut = g_lut_f32.to(device)
    K128 = K_dim // 128
    signs_view = signs_k.to(device=device, dtype=torch.bfloat16).view(1, 1, K_dim)
    t_idx = torch.arange(64, device=device, dtype=torch.int64)

    ext = None
    try:
        from .blackwell_mma import get_blackwell_mma_ext

        cand_ext = get_blackwell_mma_ext()
        if hasattr(cand_ext, "v46_trellis_v3_dequant_bf16"):
            ext = cand_ext
    except Exception:
        ext = None

    for t_id in range(7):
        if p0_list[t_id].numel() == 0:
            continue
        all_idxs = (tier_map == t_id).nonzero(as_tuple=False).view(-1)
        if all_idxs.numel() == 0:
            continue
        b_step = 4 + t_id
        W32 = 2 * b_step
        bit_off = (63 - t_idx) * b_step  # [64]
        wi = bit_off >> 5
        sh = bit_off & 31
        wi_hi = (wi + 1).clamp(max=W32 - 1)
        use_hi = (wi + 1 < W32) & (sh > 0)
        hi_sh = (32 - sh).clamp(min=0, max=31)

        total_t = int(all_idxs.numel())
        for off in range(0, total_t, chunk_experts):
            idxs = all_idxs[off : off + chunk_experts]
            locs = loc_map[idxs]
            cnt = int(idxs.numel())
            p0_t = p0_list[t_id][locs].contiguous()
            sc_t = sc_list[t_id][locs].contiguous()
            if ext is not None:
                w_rht = torch.empty((cnt, N, K_dim), dtype=torch.bfloat16, device=device)
                ext.v46_trellis_v3_dequant_bf16(p0_t, sc_t, g_lut, w_rht, t_id, N, K_dim)
            else:
                p0_v = p0_t.view(torch.int64).reshape(cnt, K128, b_step, N)
                sc_v = sc_t.float().reshape(cnt, N)
                u64 = p0_v.permute(0, 3, 1, 2).contiguous()  # [cnt, N, K128, b_step]
                w32 = u64.view(torch.int32).to(torch.int64) & 0xFFFFFFFF  # [cnt, N, K128, W32]

                # Vectorized 64-step trellis state unpack -> [cnt, N, K128, 64]
                w_lo = w32.index_select(-1, wi)
                w_hi = w32.index_select(-1, wi_hi)
                s = torch.where(
                    use_hi.view(1, 1, 1, 64),
                    (w_lo >> sh.view(1, 1, 1, 64)) | (w_hi << hi_sh.view(1, 1, 1, 64)),
                    w_lo >> sh.view(1, 1, 1, 64),
                ) & 0x3FFF
                u = ((s * TRELLIS_V3_MULT) + TRELLIS_V3_ADD) & 0xFFFFFFFF
                out = torch.empty((cnt, N, K128, 64, 2), device=device, dtype=torch.bfloat16)
                out[..., 0] = g_lut[(u >> 24) & 0xFF]
                out[..., 1] = g_lut[(u >> 16) & 0xFF]
                w_rht = (out.reshape(cnt, N, K_dim).float() * sc_v.unsqueeze(-1)).to(torch.bfloat16)
            w_orig = torch.matmul(w_rht.view(-1, 128), H128).view(cnt, N, K_dim) * signs_view

            amax = w_orig.abs().amax(dim=(1, 2)).float().clamp_min(1e-8)
            gscales = (448.0 * 6.0) / amax
            for j, ei in enumerate(idxs.tolist()):
                qe, sfe_sw = flashinfer.fp4_quantize(
                    w_orig[j],
                    global_scale=gscales[j : j + 1],
                    sf_vec_size=16,
                    sf_use_ue8m0=False,
                    is_sf_swizzled_layout=True,
                )
                w_q[ei] = qe
                w_sf[ei] = sfe_sw.view(N, K_dim // 16)
                w_gs_inv[ei] = 1.0 / gscales[j]

    return w_q, w_sf.view(torch.float8_e4m3fn), w_gs_inv


class NVFP4PrefillShadow:
    """Per-layer SM120/SM121 NVFP4 W4A4 prefill shadow plane transcoded on GPU from `.lex4`."""

    def __init__(
        self,
        w13: torch.Tensor,
        w13_sf: torch.Tensor,
        w13_gs: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        w2_gs: torch.Tensor,
        *,
        E: int,
        H: int,
        I: int,
        top_k: int,
        gated: bool,
        a2_gs_val: float = 1.0,
    ):
        self.w13 = w13
        self.w13_sf = w13_sf
        self.w13_gs = w13_gs
        self.w2 = w2
        self.w2_sf = w2_sf
        self.w2_gs = w2_gs
        self.E = int(E)
        self.H = int(H)
        self.I = int(I)
        self.top_k = int(top_k)
        self.gated = bool(gated)
        self.device = w13.device
        self.a2_gs = torch.tensor([float(a2_gs_val)], dtype=torch.float32, device=self.device)
        self._fixed_a13_gs = float(os.environ.get("LEX4_NVFP4_PREFILL_A13_GS", "0") or "0")
        self._a13_fixed_t = (
            torch.tensor([self._fixed_a13_gs], dtype=torch.float32, device=self.device)
            if self._fixed_a13_gs > 0.0
            else None
        )

    @property
    def nbytes(self) -> int:
        return (
            self.w13.numel() * self.w13.element_size()
            + self.w13_sf.numel() * self.w13_sf.element_size()
            + self.w13_gs.numel() * self.w13_gs.element_size()
            + self.w2.numel() * self.w2.element_size()
            + self.w2_sf.numel() * self.w2_sf.element_size()
            + self.w2_gs.numel() * self.w2_gs.element_size()
        )

    @classmethod
    def from_trellis_v3_layer(cls, rt_layer: Any) -> "NVFP4PrefillShadow":
        dev = rt_layer.device
        direct = _try_quantize_nvfp4_from_bf16(rt_layer)
        if direct is not None:
            w13, w13_sf, w13_gs, w2, w2_sf, w2_gs = direct
        else:
            H128 = make_hadamard_128(dev, torch.bfloat16)
            w13, w13_sf, w13_gs = _dequant_trellis_v3_and_quantize_nvfp4(
                rt_layer.fc1_p0,
                rt_layer.fc1_sc,
                rt_layer.e_to_tier_fc1,
                rt_layer.e_to_loc_fc1,
                rt_layer.g_lut_f32,
                H128,
                rt_layer.s_in,
                rt_layer.E,
                rt_layer.fc1_n,
                rt_layer.H,
                dev,
            )
            w2, w2_sf, w2_gs = _dequant_trellis_v3_and_quantize_nvfp4(
                rt_layer.fc2_p0,
                rt_layer.fc2_sc,
                rt_layer.e_to_tier_fc2,
                rt_layer.e_to_loc_fc2,
                rt_layer.g_lut_f32,
                H128,
                rt_layer.s_mid,
                rt_layer.E,
                rt_layer.H,
                rt_layer.I,
                dev,
            )
        a2_gs_val = float(os.environ.get("LEX4_NVFP4_PREFILL_A2_GS", "1.0") or "1.0")
        return cls(
            w13, w13_sf, w13_gs, w2, w2_sf, w2_gs,
            E=rt_layer.E, H=rt_layer.H, I=rt_layer.I,
            top_k=rt_layer.top_k, gated=rt_layer.gated,
            a2_gs_val=a2_gs_val,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_nvfp4_w4a4

        T = int(hidden_states.shape[0])
        K_top = int(topk_ids.shape[1])
        x = hidden_states if (hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()) else hidden_states.to(torch.bfloat16).contiguous()
        ids = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
        w = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()

        if self._a13_fixed_t is not None:
            a13_gs = self._a13_fixed_t
        else:
            # Dynamic per-chunk global scale on GPU (zero CPU sync, zero outlier clipping across layers!)
            a13_gs = ((448.0 * 6.0) / x.abs().amax().float().clamp_min(1e-4)).view(1)

        ws = _get_shared_workspace(T, self.H, self.I, self.E, K_top, self.gated, self.device)
        return moe_nvfp4_w4a4.run_moe_w4a4(
            x, ids, w,
            self.w13, self.w13_sf, self.w13_gs,
            self.w2, self.w2_sf, self.w2_gs,
            a13_gs, self.a2_gs,
            output,
            workspace=ws,
        )


def maybe_build_nvfp4_shadow(rt_layer: Any) -> NVFP4PrefillShadow | None:
    """Build opt-in NVFP4 prefill shadow for resident SM120/SM121 Trellis-v3 MoE layers."""
    if os.environ.get("LEX4_NVFP4_PREFILL_SHADOW", "0") != "1":
        return None
    if rt_layer.pager is not None or rt_layer.codec != "trellis_l14_v3" or not rt_layer.gated:
        return None
    if rt_layer.device.type != "cuda":
        return None
    maj, _ = torch.cuda.get_device_capability(rt_layer.device)
    if maj < 12:
        return None
    return NVFP4PrefillShadow.from_trellis_v3_layer(rt_layer)
