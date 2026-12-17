"""Lexicon v4 — Universal 2-Stage Cross-Layer Convex RD `.lex4` Checkpoint Encoder.

100% model-agnostic across GLM, DeepSeek-V3/R1, Qwen3-MoE, Llama-4, Mixtral, OLMoE:
  - Auto-parses architecture geometry & routing semantics from `config.json`.
  - Reads FP8 block-128 (`*_scale_inv`) or BF16/FP16 HuggingFace safetensors checkpoints.
  - Stage 1 (`sensitivity`): Fast 1-probe (`Sym4D-10`, blk=16, per-row FP16) pass across all MoE
    layers -> exact empirical-Bayes Hessian-weighted distortion & layer-normalized output energy.
  - Global Convex RD (`allocate`): Exact O(N log N) max-heap Pareto allocator across ALL layers x
    experts x {gate_up, down} simultaneously for any target effective bpw (e.g. 2.60 bpw).
  - Stage 2 (`encode`): Single-tier exact block-LDL (`blk=4/8`) + closed-form Hessian per-row FP16
    scale refit -> bit-exact tiled `.lex4` layer files + immediate GPU runtime self-verification!
"""
from __future__ import annotations

import glob
import heapq
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .codebooks import (
    TRELLIS_L14_GAUSS_MSE,
    TRELLIS_V3_GAUSS_MSE,
    SymVQCodec,
    build_trellis_l14_lut,
    build_trellis_v3_lut,
    ldlq_quantize_matrix,
    ldlq_quantize_trellis_l14,
    ldlq_quantize_trellis_v3,
    make_hadamard_128,
    precompute_ldlq_L,
)
from .format import TIER_SPECS, codec_num_tiers, serialize_matrix_payload, write_v4_layer
from .kernels import (
    pack_sym2d_8,
    pack_sym4d_10,
    pack_sym4d_12,
    pack_sym4d_14,
    pack_sym8d_16,
)
from .runtime import LexiconV4MoELayer, LexiconV4Workspace

# Canonical data-free Gaussian N(0, I) MSEs for our 5 <=4 KiB FP8-LUT tiers (2.0..4.0 bpw)
TIER_GAUSS_MSE = (0.09108, 0.05280, 0.02688, 0.01400, 0.00852)
TIER_CODE_BPW = (2.0, 2.5, 3.0, 3.5, 4.0)


@dataclass
class MoEModelSpec:
    model_arch: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    activation: str
    swiglu_limit: float | None
    gated: bool
    scoring_func: str
    routed_scaling_factor: float
    norm_topk_prob: bool
    moe_layers: list[int]


def parse_moe_model_spec(
    model_dir: str | Path, fallback_dir: str | Path | None = None, *, dspark: bool = False
) -> MoEModelSpec:
    """Parse universal MoE geometry from HuggingFace `config.json` (flat or nested `text_config`)."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists() and fallback_dir is not None:
        cfg_path = Path(fallback_dir) / "config.json"
    cfg_raw = json.loads(cfg_path.read_text())
    cfg = cfg_raw.get("text_config", cfg_raw)
    arch = str(cfg.get("model_type") or cfg_raw.get("model_type") or "unknown_moe")
    H = int(cfg["hidden_size"])
    I = int(cfg.get("moe_intermediate_size") or cfg["intermediate_size"])
    if dspark:
        E = int(cfg.get("dspark_n_routed_experts") or cfg.get("n_routed_experts") or 128)
        top_k = int(cfg.get("dspark_num_experts_per_tok") or cfg.get("num_experts_per_tok") or 3)
        n_mtp = int(cfg.get("num_nextn_predict_layers") or cfg.get("dspark_num_hidden_layers") or 3)
        moe_layers = list(range(n_mtp))
    else:
        E = int(cfg.get("n_routed_experts") or cfg.get("num_local_experts") or cfg.get("num_experts"))
        top_k = int(cfg.get("num_experts_per_tok") or cfg.get("top_k", 8))
        n_layers = int(cfg["num_hidden_layers"])
        if "mlp_layer_types" in cfg:
            moe_layers = [i for i, t in enumerate(cfg["mlp_layer_types"]) if t == "sparse"]
        else:
            first_dense = int(cfg.get("first_k_dense_replace", 0))
            freq = int(cfg.get("moe_layer_freq", 1))
            moe_layers = [i for i in range(first_dense, n_layers) if (i - first_dense) % freq == 0]
    act = str(cfg.get("hidden_act", "silu"))
    lim = cfg.get("swiglu_limit")
    lim_f = float(lim) if lim is not None else None
    scoring = str(cfg.get("scoring_func", "softmax"))
    rscale = float(cfg.get("routed_scaling_factor", 1.0))
    norm_p = bool(cfg.get("norm_topk_prob", True))

    return MoEModelSpec(
        model_arch=f"{arch}_dspark" if dspark else arch,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        top_k=top_k,
        activation=act,
        swiglu_limit=lim_f,
        gated=True,
        scoring_func=scoring,
        routed_scaling_factor=rscale,
        norm_topk_prob=norm_p,
        moe_layers=moe_layers,
    )


def scale_overhead_bpw(H: int, I: int, gated: bool = True) -> float:
    """Exact per-row FP16 scale overhead in bits per weight."""
    fc1_n = (2 * I) if gated else I
    scale_bits = (fc1_n + H) * 16.0
    total_params = float(fc1_n * H + H * I)
    return scale_bits / total_params


def build_all_codecs(device: torch.device) -> dict[int, SymVQCodec]:
    """Train the 5 canonical universal data-free FP8-LUT codebooks (deterministic seed=2026)."""
    return {
        0: SymVQCodec(8, 512, full_sign=False, fp8_lut=True, device=device),
        1: SymVQCodec(4, 64, full_sign=True, fp8_lut=True, device=device),
        2: SymVQCodec(4, 256, full_sign=True, fp8_lut=True, device=device),
        3: SymVQCodec(4, 1024, full_sign=True, fp8_lut=True, device=device),
        4: SymVQCodec(2, 64, full_sign=True, fp8_lut=True, device=device),
    }


def pack_tier_planes(tier: int, idx: torch.Tensor, sgn: torch.Tensor):
    if tier == 0:
        return pack_sym8d_16(idx, sgn), None, None
    if tier == 1:
        p0, p1 = pack_sym4d_10(idx, sgn)
        return p0, p1, None
    if tier == 2:
        p0, p1 = pack_sym4d_12(idx, sgn)
        return p0, p1, None
    if tier == 3:
        return pack_sym4d_14(idx, sgn)
    if tier == 4:
        return pack_sym2d_8(idx, sgn), None, None
    raise ValueError(f"Unknown tier {tier}")


def dequant_fp8_block128(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    M, N = w_fp8.shape
    w = w_fp8.to(torch.float32).view(M // 128, 128, N // 128, 128)
    s = scale_inv.to(torch.float32).view(M // 128, 1, N // 128, 1)
    return (w * s).reshape(M, N).to(torch.bfloat16)


def _is_mtp_key(key: str) -> bool:
    """Return True for Multi-Token Prediction (MTP) / DSpark draft layers (never encoded as trunk)."""
    return key.startswith(("mtp.", "dspark.")) or ".mtp." in key or ".dspark." in key


_FP4_E2M1_TABLE_CPU = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_E2M1_TABLES: dict[str, torch.Tensor] = {}


def _ue8m0_to_float32(scale: torch.Tensor) -> torch.Tensor:
    """Decode OCP MXFP E8M0 scale tensor (float8_e8m0fnu or uint8 raw bits) to exact float32."""
    if scale.dtype == torch.uint8:
        u = scale.to(torch.int32)
        out = torch.ldexp(torch.ones_like(u, dtype=torch.float32), u - 127)
        return torch.where(u == 255, torch.tensor(float("nan"), device=scale.device), out)
    return scale.to(torch.float32)


def dequant_mxfp4_block32(w_raw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Bit-exact OCP MXFP4 E2M1 block-32 dequantizer matching DeepSeek-V4.1 `inference/convert.py`.

    `w_raw`: `[out_dim, in_dim // 2]` packed nibbles (uint8/int8/float4_e2m1fn_x2), low nibble first.
    `scale`: `[out_dim, in_dim // 32]` E8M0 (float8_e8m0fnu or uint8) power-of-two block scales.
    """
    dev = w_raw.device
    dev_key = str(dev)
    lut = _FP4_E2M1_TABLES.get(dev_key)
    if lut is None:
        lut = _FP4_E2M1_TABLE_CPU.to(dev)
        _FP4_E2M1_TABLES[dev_key] = lut
    u8 = w_raw.view(torch.uint8)
    out_dim, half_in = int(u8.shape[0]), int(u8.shape[1])
    in_dim = half_in * 2
    low = (u8 & 0x0F).to(torch.int32)
    high = ((u8 >> 4) & 0x0F).to(torch.int32)
    vals = torch.stack((lut[low], lut[high]), dim=-1).reshape(out_dim, in_dim // 32, 32)
    sc = _ue8m0_to_float32(scale).reshape(out_dim, in_dim // 32, 1)
    return (vals * sc).reshape(out_dim, in_dim).to(torch.bfloat16)


def dequant_fp8_block32(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Block-32x32 FP8 (E4M3 + UE8M0/FP32 scale) dequantizer for DeepSeek-V4.1 linear/expert weights."""
    M, N = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    w = w_fp8.to(torch.float32).view(M // 32, 32, N // 32, 32)
    s = _ue8m0_to_float32(scale).view(M // 32, 1, N // 32, 1)
    return (w * s).reshape(M, N).to(torch.bfloat16)


def _dequant_maybe_fp8(
    t: torch.Tensor,
    sf,
    key: str,
    keys: set[str],
    device: torch.device,
) -> torch.Tensor:
    sc_key = key + "_scale_inv"
    if sc_key in keys and t.dtype == torch.float8_e4m3fn:
        sc = sf.get_tensor(sc_key)
        if t.ndim == 2:
            return dequant_fp8_block128(
                t.to(device, non_blocking=True),
                sc.to(device, non_blocking=True),
            ).cpu()
        if t.ndim == 3:
            out = torch.empty(t.shape, dtype=torch.bfloat16)
            for e in range(t.shape[0]):
                out[e] = dequant_fp8_block128(
                    t[e].to(device, non_blocking=True),
                    sc[e].to(device, non_blocking=True),
                ).cpu()
            return out
    # DeepSeek-V4.1 OCP MXFP4 / FP8 block-32 format: `<prefix>.weight` + `<prefix>.scale`
    if key.endswith(".weight"):
        ds_sc_key = key[:-7] + ".scale"
        if ds_sc_key in keys:
            sc = sf.get_tensor(ds_sc_key)
            if t.ndim == 2 and t.dtype != torch.float8_e4m3fn and int(t.shape[0]) == int(sc.shape[0]) and int(t.shape[1]) == int(sc.shape[1]) * 16:
                return dequant_mxfp4_block32(
                    t.to(device, non_blocking=True),
                    sc.to(device, non_blocking=True),
                ).cpu()
            if t.ndim == 2 and t.dtype == torch.float8_e4m3fn and int(t.shape[0]) == int(sc.shape[0]) * 32 and int(t.shape[1]) == int(sc.shape[1]) * 32:
                return dequant_fp8_block32(
                    t.to(device, non_blocking=True),
                    sc.to(device, non_blocking=True),
                ).cpu()
    return t.to(torch.bfloat16).contiguous()


class UniversalMoESource:
    """Model-agnostic safetensors shard index & layer weight loader.

    Supports per-expert 2D checkpoints (GLM, DeepSeek-V3/V4.1 MXFP4 & FP8, Qwen3-MoE)
    and fused 3D expert tensors (`gate_up_proj [E, 2*I, H]`, `down_proj [E, H, I]`,
    as used by Qwen4-35B-A3B and Llama-4), while strictly excluding `mtp.`/`dspark.` draft layers.
    """

    def __init__(
        self,
        source_dir: str | Path,
        spec: MoEModelSpec,
        non_moe_dir: str | Path | None = None,
        *,
        dspark: bool = False,
    ):
        self.source_dir = Path(source_dir)
        self.non_moe_dir = Path(non_moe_dir) if non_moe_dir else self.source_dir
        self.spec = spec
        self.dspark = bool(dspark)
        self.layer_shards: dict[int, list[str]] = {L: [] for L in spec.moe_layers}
        self.layer_prefix: str = "mtp." if self.dspark else "model.layers."
        self.experts_subpath: str = ".ffn.experts." if self.dspark else ".mlp.experts."
        self.bias_map: dict[int, tuple[str, str]] = {}
        self._index_shards()

    def _parse_layer_key(self, k: str) -> tuple[str, int] | None:
        if self.dspark:
            if not k.startswith("mtp."):
                return None
            parts = k.split(".")
            if len(parts) < 3 or not parts[1].isdigit():
                return None
            return "mtp.", int(parts[1])
        if _is_mtp_key(k):
            return None
        parts = k.split(".")
        if "layers" not in parts:
            return None
        li = parts.index("layers")
        if li + 1 >= len(parts) or not parts[li + 1].isdigit():
            return None
        prefix = ".".join(parts[:li + 1]) + "."
        return prefix, int(parts[li + 1])

    def _index_shards(self) -> None:
        want = set(self.spec.moe_layers)
        idx_file = self.source_dir / "model.safetensors.index.json"
        if idx_file.exists():
            wm = json.loads(idx_file.read_text()).get("weight_map", {})
            by_l: dict[int, set[str]] = {L: set() for L in want}
            for k, fname in wm.items():
                parsed = self._parse_layer_key(k)
                if parsed is None:
                    continue
                pref, L = parsed
                if L in want:
                    if ".mlp.experts." in k or ".ffn.experts." in k:
                        self.layer_prefix = pref
                        self.experts_subpath = ".ffn.experts." if ".ffn.experts." in k else ".mlp.experts."
                        by_l[L].add(str(self.source_dir / fname))
                    elif k.endswith("e_score_correction_bias") or k.endswith(".ffn.gate.bias") or k.endswith(".mlp.gate.bias"):
                        self.bias_map[L] = (str(self.source_dir / fname), k)
            for L, s in by_l.items():
                self.layer_shards[L] = sorted(s)
        else:
            for f in sorted(glob.glob(str(self.source_dir / "*.safetensors"))):
                with safe_open(f, framework="pt", device="cpu") as sf:
                    hit = set()
                    for k in sf.keys():
                        parsed = self._parse_layer_key(k)
                        if parsed is None:
                            continue
                        pref, L = parsed
                        if L not in want:
                            continue
                        if ".mlp.experts." in k or ".ffn.experts." in k:
                            self.layer_prefix = pref
                            self.experts_subpath = ".ffn.experts." if ".ffn.experts." in k else ".mlp.experts."
                            hit.add(L)
                        elif k.endswith("e_score_correction_bias") or k.endswith(".ffn.gate.bias") or k.endswith(".mlp.gate.bias"):
                            self.bias_map[L] = (f, k)
                    for L in hit:
                        self.layer_shards[L].append(f)

        # Fallback for router bias in non_moe_dir (e.g. when source_dir only has expert shards)
        if len(self.bias_map) < len(want) and self.non_moe_dir != self.source_dir:
            nm_idx = self.non_moe_dir / "model.safetensors.index.json"
            if nm_idx.exists():
                wm = json.loads(nm_idx.read_text()).get("weight_map", {})
                for k, fname in wm.items():
                    parsed = self._parse_layer_key(k)
                    if parsed is None:
                        continue
                    _, L = parsed
                    if L in want and L not in self.bias_map and (
                        k.endswith("e_score_correction_bias") or k.endswith(".ffn.gate.bias") or k.endswith(".mlp.gate.bias")
                    ):
                        self.bias_map[L] = (str(self.non_moe_dir / fname), k)

    def load_router_bias(self, layer: int) -> torch.Tensor | None:
        if layer not in self.bias_map:
            return None
        fname, key = self.bias_map[layer]
        with safe_open(fname, framework="pt", device="cpu") as sf:
            return sf.get_tensor(key).float()

    @torch.no_grad()
    def load_layer_weights(self, layer: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load `[E, I, H]` gate, `[E, I, H]` up, `[E, H, I]` down in BF16 on CPU."""
        E, H, I = self.spec.num_experts, self.spec.hidden_size, self.spec.intermediate_size
        pref = f"{self.layer_prefix}{layer}{self.experts_subpath}"
        gate_w = torch.empty((E, I, H), dtype=torch.bfloat16)
        up_w = torch.empty((E, I, H), dtype=torch.bfloat16)
        down_w = torch.empty((E, H, I), dtype=torch.bfloat16)
        got_gate = np.zeros(E, dtype=bool)
        got_up = np.zeros(E, dtype=bool)
        got_down = np.zeros(E, dtype=bool)

        for f in self.layer_shards[layer]:
            with safe_open(f, framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for k in sorted(keys):
                    if not k.startswith(pref) or k.endswith("_scale_inv") or k.endswith(".scale"):
                        continue
                    rem = k[len(pref):]
                    # 1) Fused 3D expert tensors (Qwen4-35B-A3B, Qwen3.5, Llama-4):
                    #    `...mlp.experts.gate_up_proj[.weight]` and `...mlp.experts.down_proj[.weight]`
                    if rem in ("gate_up_proj", "gate_up_proj.weight", "w13_weight"):
                        w3 = _dequant_maybe_fp8(sf.get_tensor(k), sf, k, keys, device)
                        if w3.shape == (E, 2 * I, H):
                            pass
                        elif w3.shape == (E, H, 2 * I) and H != 2 * I:
                            w3 = w3.transpose(1, 2).contiguous()
                        else:
                            raise ValueError(
                                f"Unexpected fused gate_up_proj shape {tuple(w3.shape)} for {k} "
                                f"(expected {(E, 2 * I, H)} or {(E, H, 2 * I)})"
                            )
                        gate_w.copy_(w3[:, :I, :])
                        up_w.copy_(w3[:, I:, :])
                        got_gate[:] = True
                        got_up[:] = True
                        continue
                    if rem in ("down_proj", "down_proj.weight", "w2_weight"):
                        w3 = _dequant_maybe_fp8(sf.get_tensor(k), sf, k, keys, device)
                        if w3.shape == (E, H, I):
                            pass
                        elif w3.shape == (E, I, H) and H != I:
                            w3 = w3.transpose(1, 2).contiguous()
                        else:
                            raise ValueError(
                                f"Unexpected fused down_proj shape {tuple(w3.shape)} for {k} "
                                f"(expected {(E, H, I)} or {(E, I, H)})"
                            )
                        down_w.copy_(w3)
                        got_down[:] = True
                        continue

                    # 2) Per-expert 2D tensors (`experts.{e}.{gate_proj|up_proj|down_proj|gate_up_proj}.weight`)
                    if not k.endswith(".weight"):
                        continue
                    parts = rem.split(".")
                    if len(parts) < 2 or not parts[0].isdigit():
                        continue
                    e, proj = int(parts[0]), parts[1]
                    w = _dequant_maybe_fp8(sf.get_tensor(k), sf, k, keys, device)
                    if proj == "gate_up_proj":
                        if w.shape == (H, 2 * I) and H != 2 * I:
                            w = w.t().contiguous()
                        gate_w[e] = w[:I]
                        up_w[e] = w[I:]
                        got_gate[e] = True
                        got_up[e] = True
                    elif proj in ("gate_proj", "w1"):
                        gate_w[e] = w
                        got_gate[e] = True
                    elif proj in ("up_proj", "w3"):
                        up_w[e] = w
                        got_up[e] = True
                    elif proj in ("down_proj", "w2"):
                        down_w[e] = w
                        got_down[e] = True

        if not (got_gate.all() and got_up.all() and got_down.all()):
            raise RuntimeError(
                f"Incomplete MoE layer {layer} load from {self.layer_shards[layer]} (prefix={pref!r}): "
                f"gate={int(got_gate.sum())}/{E}, up={int(got_up.sum())}/{E}, down={int(got_down.sum())}/{E}"
            )
        return gate_w, up_w, down_w

    @torch.no_grad()
    def try_load_layer_raw_mxfp4(self, layer: int) -> dict[str, Any] | None:
        """Fast CPU-only loader for compact MXFP4 expert shards (avoids 27 GB GPU->CPU->GPU roundtrip!).

        Returns raw packed uint8 weights + uint8/e8m0 scales (`~7 GB/layer`, loads in ~2s instead of 124s!),
        or `None` if the layer is not in per-expert MXFP4 `.weight` + `.scale` format.
        """
        E, H, I = self.spec.num_experts, self.spec.hidden_size, self.spec.intermediate_size
        pref = f"{self.layer_prefix}{layer}{self.experts_subpath}"
        gw: list[torch.Tensor | None] = [None] * E
        gs: list[torch.Tensor | None] = [None] * E
        uw: list[torch.Tensor | None] = [None] * E
        us: list[torch.Tensor | None] = [None] * E
        dw: list[torch.Tensor | None] = [None] * E
        ds: list[torch.Tensor | None] = [None] * E
        for f in self.layer_shards[layer]:
            with safe_open(f, framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for k in sorted(keys):
                    if not k.startswith(pref) or not k.endswith(".weight"):
                        continue
                    rem = k[len(pref):]
                    parts = rem.split(".")
                    if len(parts) < 2 or not parts[0].isdigit():
                        return None
                    sc_k = k[:-7] + ".scale"
                    if sc_k not in keys:
                        return None
                    e, proj = int(parts[0]), parts[1]
                    t = sf.get_tensor(k)
                    sc = sf.get_tensor(sc_k)
                    if t.ndim != 2 or t.dtype == torch.float8_e4m3fn or int(t.shape[1]) != int(sc.shape[1]) * 16:
                        return None
                    if proj in ("gate_proj", "w1"):
                        gw[e], gs[e] = t, sc
                    elif proj in ("up_proj", "w3"):
                        uw[e], us[e] = t, sc
                    elif proj in ("down_proj", "w2"):
                        dw[e], ds[e] = t, sc
                    else:
                        return None
        if any(x is None for x in gw) or any(x is None for x in uw) or any(x is None for x in dw):
            return None
        return {"gw": gw, "gs": gs, "uw": uw, "us": us, "dw": dw, "ds": ds}


def route_tokens(logits: torch.Tensor, bias: torch.Tensor | None, spec: MoEModelSpec):
    lg = logits.float()
    if spec.scoring_func in ("sigmoid", "sqrtsoftplus"):
        scores = torch.sigmoid(lg) if spec.scoring_func == "sigmoid" else torch.nn.functional.softplus(lg).sqrt()
        biased = scores + bias.float().unsqueeze(0) if bias is not None else scores
        _, topk_ids = torch.topk(biased, k=spec.top_k, dim=-1, largest=True, sorted=False)
        topk_w = scores.gather(1, topk_ids)
        if spec.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        topk_w = topk_w * spec.routed_scaling_factor
    else:
        probs = torch.softmax(lg, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=spec.top_k, dim=-1, largest=True, sorted=False)
        if spec.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        topk_w = topk_w * spec.routed_scaling_factor
    return topk_ids.to(torch.int32), topk_w.to(torch.float32)


def _resolve_capture_split_dir(capture_dir: str | Path, split: str) -> Path:
    """Resolve `<dir>/<split>` directly or legacy `<dir>/out/<split>`."""
    p = Path(capture_dir)
    if (p / split).is_dir():
        return p / split
    if (p / "out" / split).is_dir():
        return p / "out" / split
    return p / split


def parse_capture_dirs(capture_dirs: str | Path | list[str | Path]) -> list[tuple[str, Path]]:
    """Normalize single path, comma-separated paths, or list of paths into `[(label, Path), ...]`."""
    if isinstance(capture_dirs, (str, Path)):
        raw = [s.strip() for s in str(capture_dirs).split(",") if s.strip()]
    else:
        raw = [str(s).strip() for s in capture_dirs if str(s).strip()]
    out: list[tuple[str, Path]] = []
    seen: dict[str, int] = {}
    for item in raw:
        if "=" in item and not Path(item).exists():
            lbl, pstr = item.split("=", 1)
            lbl = lbl.strip()
            p = Path(pstr.strip())
        else:
            p = Path(item)
            lbl = p.name
        cnt = seen.get(lbl, 0)
        seen[lbl] = cnt + 1
        if cnt > 0:
            lbl = f"{lbl}_{cnt}"
        out.append((lbl, p))
    if not out:
        raise ValueError("At least one capture directory is required")
    return out


def load_captured_tokens(
    capture_dir: str | Path,
    split: str,
    layer: int,
    max_tokens: int,
    *,
    stratified: bool = True,
):
    """Load `(x_bf16, logits_fp32)` for `layer` using water-filling stratified sampling across ALL files.

    Water-filling keeps 100% of small files (e.g. short code/tool prompts) while distributing the
    remaining token budget evenly across all larger document chunks so every topic/file is represented.
    """
    base = _resolve_capture_split_dir(capture_dir, split)
    files = sorted(glob.glob(str(base / f"L{layer:02d}_*.pt")))
    if not files:
        files = sorted(glob.glob(str(base / f"L{layer}_*.pt")))
    if not files:
        raise FileNotFoundError(f"No capture files for L{layer} in {base}")
    if not stratified:
        xs, ls, got = [], [], 0
        for f in files:
            obj = torch.load(f, map_location="cpu", weights_only=False)
            x, lg = obj["x"], obj["logits"]
            need = min(len(x), max_tokens - got)
            xs.append(x[:need].to(torch.bfloat16))
            ls.append(lg[:need].to(torch.float32))
            got += need
            if got >= max_tokens:
                break
        return torch.cat(xs, dim=0), torch.cat(ls, dim=0)

    cap = max(256, int(math.ceil(2.0 * max_tokens / len(files)))) if max_tokens > 0 else 0
    chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
    for f in files:
        obj = torch.load(f, map_location="cpu", weights_only=False)
        x, lg = obj["x"], obj["logits"]
        n = len(x)
        if cap > 0 and n > cap:
            idx = torch.linspace(0, n - 1, cap).long()
            x, lg = x[idx], lg[idx]
        chunks.append((x.to(torch.bfloat16), lg.to(torch.float32)))

    lens = [len(c[0]) for c in chunks]
    tot = sum(lens)
    if max_tokens > 0 and tot > max_tokens:
        lo, hi = 1, max(lens)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if sum(min(l, mid) for l in lens) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        q = lo
        rem = max_tokens - sum(min(l, q) for l in lens)
        xs, ls = [], []
        for x, lg in chunks:
            n = len(x)
            take = min(n, q + (1 if rem > 0 and n > q else 0))
            if take > q:
                rem -= 1
            if take < n:
                idx = torch.linspace(0, n - 1, take).long()
                x, lg = x[idx], lg[idx]
            xs.append(x)
            ls.append(lg)
    else:
        xs = [c[0] for c in chunks]
        ls = [c[1] for c in chunks]
    return torch.cat(xs, dim=0), torch.cat(ls, dim=0)


def apply_rht128(t: torch.Tensor, H128: torch.Tensor, signs: torch.Tensor | None = None) -> torch.Tensor:
    sh = t.shape
    x = t.float()
    if signs is not None:
        x = x * signs.float()
    x = x.reshape(-1, 128) @ H128
    return x.reshape(sh)


def inv_rht128(t: torch.Tensor, H128_t: torch.Tensor, signs: torch.Tensor | None = None) -> torch.Tensor:
    sh = t.shape
    x = (t.float().reshape(-1, 128) @ H128_t).reshape(sh)
    if signs is not None:
        x = x * signs.float()
    return x.to(torch.bfloat16)


def make_layer_signs(layer: int, H: int, I: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic per-layer RHT sign vectors (identical between Stage 1 & Stage 2)."""
    gen = torch.Generator(device=device).manual_seed(20260400 + int(layer))
    s_in = (torch.randint(0, 2, (H,), generator=gen, device=device) * 2 - 1).float()
    s_mid = (torch.randint(0, 2, (I,), generator=gen, device=device) * 2 - 1).float()
    return s_in, s_mid


def group_tokens_by_expert(ids_np: np.ndarray, w_np: np.ndarray, E: int):
    N_tok, K_top = ids_np.shape
    flat_e = ids_np.reshape(-1)
    flat_t = np.repeat(np.arange(N_tok, dtype=np.int32), K_top)
    flat_w = w_np.reshape(-1).astype(np.float32)
    ord_e = np.argsort(flat_e, kind="mergesort")
    s_e = flat_e[ord_e]
    s_t = flat_t[ord_e]
    s_w = flat_w[ord_e]
    bounds = np.searchsorted(s_e, np.arange(E + 1))
    mass = np.zeros(E, dtype=np.float64)
    np.add.at(mass, flat_e, flat_w)
    mass /= max(mass.sum(), 1e-12)
    return s_t, s_w, bounds, mass


@torch.no_grad()
def compute_expert_hessians_multidomain(
    dom_batches: list[tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]],
    e: int,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    H_in_global: torch.Tensor,
    H128: torch.Tensor,
    s_in: torch.Tensor,
    s_mid: torch.Tensor,
    swiglu_limit: float | None,
    device: torch.device,
    *,
    base_damp: float = 0.15,
    cold_damp: float = 0.50,
    bos_clip_mult: float = 3.0,
    keep_dom_data: bool = False,
):
    """BOS-safe multi-domain empirical-Bayes Hessians with domain-robust isotropic shrinkage.

    - Caps per-token `||mid||` at `bos_clip_mult * median(||mid||)` when accumulating `He_mid` so
      massive-activation BOS/attention-sink tokens get bounded (e.g. 9x) priority instead of
      300,000x rank-1 dominance over normal tokens.
    - Applies unified isotropic damping (`base_damp + cold_damp * 300 / (n_e + 300)`) consistently
      to both `L_unit` and `refit_H`, preventing calibration-subspace overfitting on unseen domains.
    """
    H, I = wg.shape[1], wg.shape[0]
    He_in = torch.zeros((H, H), dtype=torch.float32, device=device)
    He_mid = torch.zeros((I, I), dtype=torch.float32, device=device)
    n_e = 0
    dom_data = []
    all_mid_norms = []
    mid_chunks = []

    for x_gpu, s_t, s_w, bounds in dom_batches:
        tok_idx = s_t[bounds[e]:bounds[e + 1]]
        tok_wts = s_w[bounds[e]:bounds[e + 1]]
        n_d = len(tok_idx)
        n_e += n_d
        if n_d == 0:
            if keep_dom_data:
                dom_data.append(None)
            continue
        ti = torch.from_numpy(tok_idx).to(device, dtype=torch.long)
        wt = torch.from_numpy(tok_wts).to(device, dtype=torch.float32)
        xe = x_gpu.index_select(0, ti)
        for off in range(0, n_d, 4096):
            xr = apply_rht128(xe[off:off + 4096], H128, s_in)
            He_in.addmm_(xr.t(), xr)
        gc = F.linear(xe, wg).float()
        uc = F.linear(xe, wu).float()
        if swiglu_limit is not None and swiglu_limit > 0.0:
            gc = gc.clamp(max=swiglu_limit)
            uc = uc.clamp(min=-swiglu_limit, max=swiglu_limit)
        mid_c = F.silu(gc) * uc
        mn = mid_c.norm(dim=-1)
        all_mid_norms.append(mn)
        mid_chunks.append((mid_c, mn))
        if keep_dom_data:
            ye_c = F.linear(mid_c.to(torch.bfloat16), wd).float()
            dom_data.append((xe, wt, mid_c, ye_c))

    if n_e >= 32:
        med_mn = float(torch.cat(all_mid_norms).median().item())
        cap_mn = max(bos_clip_mult * med_mn, 1e-4)
        for mid_c, mn in mid_chunks:
            scale = (cap_mn / mn.clamp_min(1e-8)).clamp_max(1.0)
            for off in range(0, len(mid_c), 4096):
                mr = apply_rht128(mid_c[off:off + 4096] * scale[off:off + 4096].unsqueeze(1), H128, s_mid)
                He_mid.addmm_(mr.t(), mr)
        He_in /= float(n_e)
        He_mid /= float(n_e)
        w_sh = n_e / (n_e + 1500.0)
        H_in_e = w_sh * He_in + (1.0 - w_sh) * H_in_global
        damp_in = base_damp + cold_damp * (300.0 / (float(n_e) + 300.0))
        damp_mid = max(base_damp, 250.0 / float(n_e))
    else:
        H_in_e = H_in_global
        He_mid = torch.eye(I, device=device, dtype=torch.float32)
        damp_in = max(base_damp + cold_damp, 0.025)
        damp_mid = max(base_damp + cold_damp, 0.05)

    H_in_refit = H_in_e.clone()
    H_in_refit.diagonal().add_(max(damp_in * float(H_in_e.diagonal().mean().item()), 1e-6))
    H_mid_refit = He_mid.clone()
    H_mid_refit.diagonal().add_(max(damp_mid * float(He_mid.diagonal().mean().item()), 1e-6))
    return H_in_e, He_mid, H_in_refit, H_mid_refit, damp_in, damp_mid, n_e, dom_data


@torch.no_grad()
def compute_shifted_down_target_and_hessian(
    dom_batches: list[tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]],
    e: int,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wg_q: torch.Tensor,
    wu_q: torch.Tensor,
    Wd_r: torch.Tensor,
    H128: torch.Tensor,
    s_mid: torch.Tensor,
    swiglu_limit: float | None,
    device: torch.device,
    *,
    base_damp: float = 0.30,
    cold_damp: float = 0.50,
    bos_clip_mult: float = 3.0,
    min_shift_tokens: int = 64,
    max_rel_shift: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantized-activation `down_proj` shift target & BOS-safe Hessian.

    Minimizes `sum_t ||W * rht(mid_q(t)) - Wd_r * rht(mid_c(t))||^2 + lam * ||W - Wd_r||_F^2`,
    absorbing linear gain/rotation error from quantized `gate_up` into `Wd_target` BEFORE
    quantizing `down_proj`, while computing `He_mid_q` on the true quantized SwiGLU activations.
    Falls back cleanly to `(Wd_r, I)` for cold experts (`n_e < 32`) and enforces a trust-region
    cap (`max_rel_shift`) so ill-conditioned experts never destabilize OOD.
    """
    I = wg.shape[0]
    He_qq = torch.zeros((I, I), dtype=torch.float32, device=device)
    He_qc = torch.zeros((I, I), dtype=torch.float32, device=device)
    n_e = 0
    all_norms: list[torch.Tensor] = []
    pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for x_gpu, s_t, _, bounds in dom_batches:
        tok_idx = s_t[bounds[e]:bounds[e + 1]]
        n_d = len(tok_idx)
        n_e += n_d
        if n_d == 0:
            continue
        ti = torch.from_numpy(tok_idx).to(device, dtype=torch.long)
        xe = x_gpu.index_select(0, ti)

        gc = F.linear(xe, wg).float()
        uc = F.linear(xe, wu).float()
        gq = F.linear(xe, wg_q).float()
        uq = F.linear(xe, wu_q).float()
        if swiglu_limit is not None and swiglu_limit > 0.0:
            gc = gc.clamp(max=swiglu_limit)
            uc = uc.clamp(min=-swiglu_limit, max=swiglu_limit)
            gq = gq.clamp(max=swiglu_limit)
            uq = uq.clamp(min=-swiglu_limit, max=swiglu_limit)
        mid_c = F.silu(gc) * uc
        mid_q = (F.silu(gq) * uq).to(torch.bfloat16).float()
        mn = torch.maximum(mid_c.norm(dim=-1), mid_q.norm(dim=-1))
        all_norms.append(mn)
        pairs.append((mid_c, mid_q, mn))

    if n_e < 32:
        He_id = torch.eye(I, device=device, dtype=torch.float32)
        damp_mid = max(base_damp + cold_damp, 0.05)
        H_ref = He_id.clone()
        H_ref.diagonal().add_(damp_mid)
        return Wd_r, He_id, H_ref, damp_mid

    med_mn = float(torch.cat(all_norms).median().item())
    cap_mn = max(bos_clip_mult * med_mn, 1e-4)
    for mid_c, mid_q, mn in pairs:
        scale = (cap_mn / mn.clamp_min(1e-8)).clamp_max(1.0)
        for off in range(0, len(mid_c), 4096):
            sc = scale[off:off + 4096].unsqueeze(1)
            mr_c = apply_rht128(mid_c[off:off + 4096] * sc, H128, s_mid)
            mr_q = apply_rht128(mid_q[off:off + 4096] * sc, H128, s_mid)
            He_qq.addmm_(mr_q.t(), mr_q)
            He_qc.addmm_(mr_q.t(), mr_c)

    He_qq /= float(n_e)
    He_qc /= float(n_e)
    damp_mid = max(base_damp, 250.0 / float(n_e))
    lam = max(damp_mid * float(He_qq.diagonal().mean().item()), 1e-6)
    H_ref = He_qq.clone()
    H_ref.diagonal().add_(lam)

    if n_e < min_shift_tokens:
        return Wd_r, He_qq, H_ref, damp_mid

    # Solve (He_qq + lam*I) @ W_target^T = (He_qc + lam*I) @ Wd_r^T
    rhs_mat = He_qc.clone()
    rhs_mat.diagonal().add_(lam)
    try:
        W_shift = torch.linalg.solve(H_ref, rhs_mat @ Wd_r.float().t()).t()
    except RuntimeError:
        return Wd_r, He_qq, H_ref, damp_mid

    if not torch.isfinite(W_shift).all():
        return Wd_r, He_qq, H_ref, damp_mid

    # Trust-region cap on shift delta to guarantee OOD stability
    delta = W_shift - Wd_r.float()
    d_norm = float(delta.norm().item())
    w_norm = max(float(Wd_r.float().norm().item()), 1e-8)
    if max_rel_shift > 0.0 and d_norm > max_rel_shift * w_norm:
        W_shift = Wd_r.float() + delta * ((max_rel_shift * w_norm) / d_norm)

    return W_shift, He_qq, H_ref, damp_mid


@torch.no_grad()
def run_stage1_sensitivity(
    source_dir: str | Path,
    capture_dir: str | Path | list[str | Path],
    work_dir: str | Path,
    *,
    non_moe_dir: str | Path | None = None,
    layers: list[int] | None = None,
    calib_tokens: int = 24576,
    base_damp: float = 0.15,
    cold_damp: float = 0.50,
    bos_clip_mult: float = 3.0,
    device: torch.device | str = "cuda:0",
) -> Path:
    """Stage 1: Fast 1-probe (Sym4D-10, blk=16) cross-layer multi-domain exact E2E SwiGLU sensitivity."""
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = parse_moe_model_spec(source_dir, fallback_dir=non_moe_dir)
    target_layers = layers if layers is not None else spec.moe_layers
    dom_specs = parse_capture_dirs(capture_dir)
    src = UniversalMoESource(source_dir, spec, non_moe_dir=non_moe_dir)
    sens_dir = Path(work_dir) / "sensitivity"
    sens_dir.mkdir(parents=True, exist_ok=True)

    probe_codec = SymVQCodec(4, 64, full_sign=True, fp8_lut=True, device=dev)
    H128 = make_hadamard_128(dev, torch.float32)
    H128_t = H128.t().contiguous()
    E, H, I = spec.num_experts, spec.hidden_size, spec.intermediate_size

    print(
        f"[Stage1] Domains={[lbl for lbl, _ in dom_specs]} | calib_tokens/domain={calib_tokens} | "
        f"base_damp={base_damp} cold_damp={cold_damp} bos_clip={bos_clip_mult}x",
        flush=True,
    )
    t_all = time.perf_counter()
    for li, L in enumerate(target_layers):
        out_f = sens_dir / f"layer_{L:05d}.json"
        if out_f.exists():
            print(f"[Stage1] L{L:02d} ({li+1}/{len(target_layers)}): cached -> skip", flush=True)
            continue
        tL = time.perf_counter()
        gate_w, up_w, down_w = src.load_layer_weights(L, dev)
        bias = src.load_router_bias(L)
        s_in, s_mid = make_layer_signs(L, H, I, dev)

        dom_batches = []
        dom_counts: dict[str, list[int]] = {}
        H_in_global = torch.zeros((H, H), dtype=torch.float32, device=dev)
        inv_D = 1.0 / float(len(dom_specs))
        for lbl, cpath in dom_specs:
            x_cal, lg_cal = load_captured_tokens(cpath, "calib", L, calib_tokens, stratified=True)
            ids_c, w_c = route_tokens(lg_cal, bias, spec)
            s_t, s_w, bounds, _ = group_tokens_by_expert(ids_c.numpy(), w_c.numpy(), E)
            x_gpu = x_cal.to(dev)
            Hd = torch.zeros((H, H), dtype=torch.float32, device=dev)
            for off in range(0, len(x_gpu), 4096):
                xr = apply_rht128(x_gpu[off:off + 4096], H128, s_in)
                Hd.addmm_(xr.t(), xr)
            H_in_global.add_(Hd, alpha=inv_D / float(len(x_gpu)))
            dom_batches.append((x_gpu, s_t, s_w, bounds))
            dom_counts[lbl] = np.diff(bounds).astype(int).tolist()

        D_cnt = len(dom_specs)
        e2e_gu_dom = [np.zeros(E, dtype=np.float64) for _ in range(D_cnt)]
        e2e_dn_dom = [np.zeros(E, dtype=np.float64) for _ in range(D_cnt)]
        sig_dom = np.zeros(D_cnt, dtype=np.float64)
        probe_mse = np.zeros((E, 2), dtype=np.float64)

        for e in range(E):
            wg = gate_w[e].to(dev)
            wu = up_w[e].to(dev)
            wd = down_w[e].to(dev)
            H_in_e, He_mid, H_in_ref, H_mid_ref, d_in, d_mid, _, dom_data = compute_expert_hessians_multidomain(
                dom_batches, e, wg, wu, wd, H_in_global, H128, s_in, s_mid, spec.swiglu_limit, dev,
                base_damp=base_damp, cold_damp=cold_damp, bos_clip_mult=bos_clip_mult, keep_dom_data=True,
            )
            W_gu = torch.cat([apply_rht128(wg, H128, s_in), apply_rht128(wu, H128, s_in)], dim=0)
            Wd_r = apply_rht128(wd, H128, s_mid)
            L_in = precompute_ldlq_L(H_in_e, blk=16, damp_rel=d_in)
            L_md = precompute_ldlq_L(He_mid, blk=16, damp_rel=d_mid)
            Q_gu, _ = ldlq_quantize_matrix(
                W_gu, None, probe_codec.encode_decode, vec_dim=4, ldlq_block=16, group_size=H,
                scale_dtype="fp16", L_unit_cached=L_in, refit_H=H_in_ref,
            )
            Q_dn, _ = ldlq_quantize_matrix(
                Wd_r, None, probe_codec.encode_decode, vec_dim=4, ldlq_block=16, group_size=I,
                scale_dtype="fp16", L_unit_cached=L_md, refit_H=H_mid_ref,
            )
            d_gu = W_gu - Q_gu
            d_dn = Wd_r - Q_dn
            probe_mse[e, 0] = ((d_gu @ H_in_ref) * d_gu).sum().item() / max(((W_gu @ H_in_ref) * W_gu).sum().item(), 1e-12)
            probe_mse[e, 1] = ((d_dn @ H_mid_ref) * d_dn).sum().item() / max(((Wd_r @ H_mid_ref) * Wd_r).sum().item(), 1e-12)

            # Exact BOS-safe end-to-end nonlinear SwiGLU distortion for gate_up and down separately!
            wg_q = inv_rht128(Q_gu[:I], H128_t, s_in)
            wu_q = inv_rht128(Q_gu[I:], H128_t, s_in)
            wd_q = inv_rht128(Q_dn, H128_t, s_mid)
            for di, dd in enumerate(dom_data):
                if dd is None:
                    continue
                xe, wt, mid_c, ye_c = dd
                yn = ye_c.norm(dim=-1)
                y_cap = max(bos_clip_mult * float(yn.median().item()), 1e-4)
                tok_clip = (y_cap / yn.clamp_min(1e-8)).clamp_max(1.0).pow(2) * wt.pow(2)
                sig_dom[di] += (ye_c.pow(2).sum(dim=-1) * tok_clip).sum().item()
                gq = F.linear(xe, wg_q).float()
                uq = F.linear(xe, wu_q).float()
                if spec.swiglu_limit is not None and spec.swiglu_limit > 0.0:
                    gq = gq.clamp(max=spec.swiglu_limit)
                    uq = uq.clamp(min=-spec.swiglu_limit, max=spec.swiglu_limit)
                mid_q = (F.silu(gq) * uq).to(torch.bfloat16)
                y_from_gu = F.linear(mid_q, wd).float()
                y_from_dn = F.linear(mid_c.to(torch.bfloat16), wd_q).float()
                e2e_gu_dom[di][e] = ((y_from_gu - ye_c).pow(2).sum(dim=-1) * tok_clip).sum().item()
                e2e_dn_dom[di][e] = ((y_from_dn - ye_c).pow(2).sum(dim=-1) * tok_clip).sum().item()

        rel_e2e_gu_domains: dict[str, list[float]] = {}
        rel_e2e_dn_domains: dict[str, list[float]] = {}
        dom_est_snrs: list[str] = []
        for di, (lbl, _) in enumerate(dom_specs):
            sd = max(float(sig_dom[di]), 1e-12)
            rg = e2e_gu_dom[di] / sd
            rd = e2e_dn_dom[di] / sd
            rel_e2e_gu_domains[lbl] = rg.tolist()
            rel_e2e_dn_domains[lbl] = rd.tolist()
            snr_d = -10.0 * math.log10(max(float(rg.sum() + rd.sum()), 1e-12))
            dom_est_snrs.append(f"{lbl}={snr_d:5.2f}dB")

        tot_cnt = np.sum([np.array(v) for v in dom_counts.values()], axis=0)
        rec = {
            "schema": "v4.1_multidomain_e2e",
            "layer": int(L),
            "domains": [lbl for lbl, _ in dom_specs],
            "calib_tokens_per_domain": int(calib_tokens),
            "base_damp": float(base_damp),
            "cold_damp": float(cold_damp),
            "bos_clip_mult": float(bos_clip_mult),
            "rel_e2e_gu_domains": rel_e2e_gu_domains,
            "rel_e2e_dn_domains": rel_e2e_dn_domains,
            "probe_mse_gu": probe_mse[:, 0].tolist(),
            "probe_mse_dn": probe_mse[:, 1].tolist(),
            "tok_counts_domains": dom_counts,
            "cold_experts_lt32": int((tot_cnt < 32).sum()),
            "elapsed_s": round(time.perf_counter() - tL, 1),
        }
        tmp = out_f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, out_f)
        print(
            f"[Stage1] L{L:02d} ({li+1:2d}/{len(target_layers)}): {rec['elapsed_s']:5.1f}s | "
            f"probe2.5 E2E SNR: {' '.join(dom_est_snrs)} | cold<32={rec['cold_experts_lt32']}",
            flush=True,
        )
        del dom_batches
        torch.cuda.empty_cache()

    print(f"[Stage1] Completed {len(target_layers)} layers in {(time.perf_counter() - t_all)/60:.1f} min.", flush=True)
    return sens_dir


def solve_global_rd_allocation(
    source_dir: str | Path,
    work_dir: str | Path,
    target_eff_bpw: float = 2.50,
    layers: list[int] | None = None,
    non_moe_dir: str | Path | None = None,
    uniform_prior: float = 0.35,
    codec: str = "symvq",
    min_tier: int = 0,
    max_tier: int | None = None,
) -> Path:
    """Exact O(N log N) cross-layer convex RD allocator across ALL layers x experts x {gate_up, down}.

    Supports v4.1 SymVQ (5 tiers: 2.0..4.0), v4.2 Trellis-L14 (5 tiers: 2.0..4.0), and
    v4.4 Lex4 v3 (`trellis_l14_v3`, 7 tiers: 2.0..5.0 bpw) with configurable `[min_tier, max_tier]`.
    """
    spec = parse_moe_model_spec(source_dir, fallback_dir=non_moe_dir)
    target_layers = layers if layers is not None else spec.moe_layers
    sens_dir = Path(work_dir) / "sensitivity"
    sc_bpw = scale_overhead_bpw(spec.hidden_size, spec.intermediate_size, spec.gated)

    n_tiers = codec_num_tiers(codec)
    tier_bpw = tuple(2.0 + 0.5 * t for t in range(n_tiers))
    min_t = max(0, int(min_tier))
    max_t = (n_tiers - 1) if max_tier is None else min(n_tiers - 1, int(max_tier))
    assert 0 <= min_t <= max_t < n_tiers, f"Invalid tier bounds [{min_t}, {max_t}] for codec={codec}"
    min_bpw = tier_bpw[min_t]
    max_bpw = tier_bpw[max_t]

    target_code_bpw = float(target_eff_bpw) - sc_bpw
    if min_bpw - 1e-4 <= target_code_bpw < min_bpw:
        target_code_bpw = min_bpw
    elif max_bpw < target_code_bpw <= max_bpw + 1e-4:
        target_code_bpw = max_bpw
    assert min_bpw <= target_code_bpw <= max_bpw, (
        f"Target code bpw {target_code_bpw:.4f} out of [{min_bpw}, {max_bpw}] (min_tier={min_t}, max_tier={max_t})"
    )

    E = spec.num_experts
    nL = len(target_layers)
    slots_per_expert = 3 if spec.gated else 2  # gate_up=2 slots, down=1 slot
    total_slots = nL * E * slots_per_expert
    avail_halfbit_steps = int(round((target_code_bpw - min_bpw) * total_slots / 0.5))

    def _win_p98(v: np.ndarray, mult: float = 3.0) -> np.ndarray:
        p98 = float(np.percentile(v, 98.0))
        return np.minimum(v, mult * p98) if p98 > 0.0 else v

    # Build distortion table D[li, e, mi, t] (mi=0: gate_up cost=2, mi=1: down cost=1)
    D = np.zeros((nL, E, 2, n_tiers), dtype=np.float64)
    if codec == "trellis_l14_v3":
        gauss_mse = TRELLIS_V3_GAUSS_MSE
    elif codec == "trellis_l14":
        gauss_mse = TRELLIS_L14_GAUSS_MSE
    else:
        gauss_mse = TIER_GAUSS_MSE
    ratios = np.array(gauss_mse, dtype=np.float64) / gauss_mse[1]
    codec_gain = (gauss_mse[1] / TIER_GAUSS_MSE[1]) if codec in ("trellis_l14", "trellis_l14_v3") else 1.0
    u = float(uniform_prior)
    for li, L in enumerate(target_layers):
        rec = json.loads((sens_dir / f"layer_{L:05d}.json").read_text())
        if "rel_e2e_gu_domains" in rec:
            doms = rec["domains"]
            eg = np.mean([_win_p98(np.array(rec["rel_e2e_gu_domains"][d], dtype=np.float64), 3.0) for d in doms], axis=0)
            ed = np.mean([_win_p98(np.array(rec["rel_e2e_dn_domains"][d], dtype=np.float64), 3.0) for d in doms], axis=0)
            eg_eff = ((1.0 - u) * eg + u * float(eg.mean())) * codec_gain
            ed_eff = ((1.0 - u) * ed + u * float(ed.mean())) * codec_gain
            D[li, :, 0, :] = eg_eff[:, None] * ratios[None, :]
            D[li, :, 1, :] = ed_eff[:, None] * ratios[None, :]
        else:
            wn = np.array(rec["w_norm"], dtype=np.float64)
            p98 = float(np.percentile(wn, 98.0))
            if p98 > 0.0:
                wn = np.minimum(wn, 2.5 * p98)
                wn /= max(float(wn.sum()), 1e-12)
            wn = (1.0 - u) * wn + u / float(E)
            m_gu = np.array(rec["probe_mse_gu"], dtype=np.float64)
            m_dn = np.array(rec["probe_mse_dn"], dtype=np.float64)
            D[li, :, 0, :] = (wn * 1.2 * m_gu * codec_gain)[:, None] * ratios[None, :]
            D[li, :, 1, :] = (wn * 1.0 * m_dn * codec_gain)[:, None] * ratios[None, :]

    # Exact greedy convex-hull slope max-heap (O(N log N), < 0.1s for 24,192 matrices!)
    choice = np.full((nL, E, 2), min_t, dtype=np.int32)
    costs = (2 if spec.gated else 1, 1)

    def _best_hull_move(li: int, e: int, mi: int, cur: int):
        if cur >= max_t:
            return None
        c_base = costs[mi]
        best_slope, best_nxt, best_c = -1.0, -1, 0
        d_cur = D[li, e, mi, cur]
        for nxt in range(cur + 1, max_t + 1):
            sc = c_base * (nxt - cur)
            slope = (d_cur - D[li, e, mi, nxt]) / float(sc)
            if slope > best_slope:
                best_slope, best_nxt, best_c = slope, nxt, sc
        if best_slope <= 0.0:
            return None
        return (-best_slope, li, e, mi, cur, best_nxt, best_c)

    heap = []
    for li in range(nL):
        for e in range(E):
            for mi in (0, 1):
                mv = _best_hull_move(li, e, mi, min_t)
                if mv is not None:
                    heapq.heappush(heap, mv)

    used_steps = 0
    while heap and used_steps < avail_halfbit_steps:
        neg_s, li, e, mi, cur, nxt, sc = heapq.heappop(heap)
        if choice[li, e, mi] != cur:
            continue
        if used_steps + sc > avail_halfbit_steps:
            if nxt > cur + 1 and used_steps + costs[mi] <= avail_halfbit_steps:
                sc1 = costs[mi]
                s1 = (D[li, e, mi, cur] - D[li, e, mi, cur + 1]) / float(sc1)
                heapq.heappush(heap, (-s1, li, e, mi, cur, cur + 1, sc1))
            continue
        choice[li, e, mi] = nxt
        used_steps += sc
        mv = _best_hull_move(li, e, mi, nxt)
        if mv is not None:
            heapq.heappush(heap, mv)

    real_code_bpw = min_bpw + used_steps * 0.5 / float(total_slots)
    real_eff_bpw = real_code_bpw + sc_bpw

    alloc_layers: dict[str, Any] = {}
    total_params = nL * E * ((2 * spec.intermediate_size if spec.gated else spec.intermediate_size) * spec.hidden_size + spec.hidden_size * spec.intermediate_size)
    est_gb = total_params * real_eff_bpw / 8.0 / 1e9
    est_gib = total_params * real_eff_bpw / 8.0 / (1024.0 ** 3)
    show_tiers = list(range(min_t, max_t + 1))
    tier_hdr = ",".join(f"{tier_bpw[t]:.1f}" for t in show_tiers)
    print(
        f"\n=== GLOBAL CROSS-LAYER RD ALLOCATION ({nL} layers, codec={codec}, tiers=[{tier_hdr}], "
        f"target={target_eff_bpw:.4f} -> exact={real_eff_bpw:.4f} bpw, u_prior={u:.2f}, "
        f"{est_gb:.2f} GB / {est_gib:.2f} GiB MoE) ===",
        flush=True,
    )
    for li, L in enumerate(target_layers):
        t_gu = choice[li, :, 0].tolist()
        t_dn = choice[li, :, 1].tolist()
        c_gu = [t_gu.count(t) for t in show_tiers]
        c_dn = [t_dn.count(t) for t in show_tiers]
        l_code_bpw = (sum(tier_bpw[t] * costs[0] for t in t_gu) + sum(tier_bpw[t] * costs[1] for t in t_dn)) / float(E * slots_per_expert)
        l_err = float(sum(D[li, e, 0, t_gu[e]] + D[li, e, 1, t_dn[e]] for e in range(E)))
        l_snr = -10.0 * math.log10(max(l_err, 1e-12))
        alloc_layers[str(L)] = {
            "code_bpw": round(l_code_bpw, 4),
            "eff_bpw": round(l_code_bpw + sc_bpw, 4),
            "pred_snr_db": round(l_snr, 2),
            "tier_fc1": t_gu,
            "tier_fc2": t_dn,
        }
        gu_s = ",".join(f"{c:3d}" for c in c_gu)
        dn_s = ",".join(f"{c:3d}" for c in c_dn)
        print(
            f"  L{L:02d}: {l_code_bpw + sc_bpw:.3f} bpw (pred {l_snr:5.2f} dB) | "
            f"gu=[{gu_s}] dn=[{dn_s}]",
            flush=True,
        )

    sfx = "_trellis_v3" if codec == "trellis_l14_v3" else ("_trellis" if codec == "trellis_l14" else "")
    out_path = Path(work_dir) / f"allocation_{target_eff_bpw:.2f}bpw{sfx}.json"
    out_path.write_text(json.dumps({
        "model_arch": spec.model_arch,
        "codec": codec,
        "min_tier": min_t,
        "max_tier": max_t,
        "target_eff_bpw": target_eff_bpw,
        "uniform_prior": u,
        "real_code_bpw": round(real_code_bpw, 5),
        "scale_bpw": round(sc_bpw, 5),
        "real_eff_bpw": round(real_eff_bpw, 5),
        "est_moe_gb": round(est_gb, 3),
        "est_moe_gib": round(est_gib, 3),
        "layers": alloc_layers,
    }, indent=2))
    print(f"Saved global allocation -> {out_path}", flush=True)
    return out_path


def make_uniform_allocation(
    source_dir: str | Path,
    work_dir: str | Path,
    *,
    tier: int = 4,
    layers: list[int] | None = None,
    non_moe_dir: str | Path | None = None,
    codec: str = "trellis_l14",
    dspark: bool = False,
) -> Path:
    """Emit a uniform-tier allocation JSON (e.g. tier=4 -> 4.00 bpw, tier=6 -> 5.00 bpw) without Stage 1."""
    n_tiers = codec_num_tiers(codec)
    if not (0 <= int(tier) < n_tiers):
        raise ValueError(f"Uniform tier must be in 0..{n_tiers - 1} for codec={codec}, got {tier}")
    spec = parse_moe_model_spec(source_dir, fallback_dir=non_moe_dir, dspark=dspark)
    target_layers = layers if layers is not None else spec.moe_layers
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    sc_bpw = scale_overhead_bpw(spec.hidden_size, spec.intermediate_size, spec.gated)
    code_bpw = 2.0 + 0.5 * int(tier)
    eff_bpw = code_bpw + sc_bpw
    E = spec.num_experts
    nL = len(target_layers)
    total_params = nL * E * (
        (2 * spec.intermediate_size if spec.gated else spec.intermediate_size) * spec.hidden_size
        + spec.hidden_size * spec.intermediate_size
    )
    est_gb = total_params * eff_bpw / 8.0 / 1e9
    est_gib = total_params * eff_bpw / 8.0 / (1024.0 ** 3)
    alloc_layers = {
        str(L): {
            "code_bpw": round(code_bpw, 4),
            "eff_bpw": round(eff_bpw, 4),
            "pred_snr_db": None,
            "tier_fc1": [int(tier)] * E,
            "tier_fc2": [int(tier)] * E,
        }
        for L in target_layers
    }
    sfx = "_trellis_v3" if codec == "trellis_l14_v3" else ("_trellis" if codec == "trellis_l14" else "")
    out_path = Path(work_dir) / f"allocation_{code_bpw:.2f}bpw_uniform{sfx}.json"
    out_path.write_text(json.dumps({
        "model_arch": spec.model_arch,
        "codec": codec,
        "target_eff_bpw": round(eff_bpw, 5),
        "uniform_prior": 1.0,
        "real_code_bpw": round(code_bpw, 5),
        "scale_bpw": round(sc_bpw, 5),
        "real_eff_bpw": round(eff_bpw, 5),
        "est_moe_gb": round(est_gb, 3),
        "est_moe_gib": round(est_gib, 3),
        "layers": alloc_layers,
    }, indent=2))
    print(
        f"Saved uniform T{tier} ({code_bpw:.2f} code / {eff_bpw:.4f} eff bpw, "
        f"{est_gb:.2f} GB / {est_gib:.2f} GiB MoE, codec={codec}) allocation -> {out_path}",
        flush=True,
    )
    return out_path


def make_hotcold_allocation(
    source_dir: str | Path,
    work_dir: str | Path,
    *,
    hot_tier: int = 3,
    cold_tier: int = 0,
    hot_count: int = 96,
    critical_layers: list[int] | None = None,
    critical_hot_count: int | None = None,
    priority_json: str | Path | None = None,
    layers: list[int] | None = None,
    non_moe_dir: str | Path | None = None,
    codec: str = "trellis_l14_v3",
) -> Path:
    """Emit a two-zone Hot/Cold allocation JSON tailored for NVMe-paged 1x Spark MoE serving.

    Hot experts (top `hot_count` per layer by priority or router-bias heuristic) get `hot_tier`
    (e.g. T2=3.0 or T3=3.5 bpw), while cold NVMe experts get `cold_tier` (e.g. T0=2.0 bpw = 2x
    faster NVMe paging & 2x more cold cache slots!). Critical boundary/Engram/drafter-tap layers
    can allocate additional hot experts via `critical_layers` / `critical_hot_count`.
    """
    n_tiers = codec_num_tiers(codec)
    assert 0 <= int(cold_tier) <= int(hot_tier) < n_tiers
    spec = parse_moe_model_spec(source_dir, fallback_dir=non_moe_dir)
    target_layers = layers if layers is not None else spec.moe_layers
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    sc_bpw = scale_overhead_bpw(spec.hidden_size, spec.intermediate_size, spec.gated)
    E = spec.num_experts
    src = UniversalMoESource(source_dir, spec, non_moe_dir=non_moe_dir)

    prio_data: dict[str, Any] = {}
    if priority_json is not None and Path(priority_json).exists():
        raw_p = json.loads(Path(priority_json).read_text())
        prio_data = raw_p.get("layers", raw_p) if isinstance(raw_p, dict) else {}

    crit_set = set(critical_layers or ())
    crit_n = int(critical_hot_count) if critical_hot_count is not None else min(E, max(hot_count, E // 2))

    alloc_layers: dict[str, Any] = {}
    tot_code_bits = 0.0
    tot_slots = 0
    for L in target_layers:
        k_hot = min(E, crit_n if L in crit_set else int(hot_count))
        order: list[int] | None = None
        rec = prio_data.get(str(L))
        if isinstance(rec, dict) and "order" in rec and len(rec["order"]) == E:
            order = [int(e) for e in rec["order"]]
        elif isinstance(rec, list) and len(rec) == E:
            if any(isinstance(x, float) for x in rec) or set(int(x) for x in rec) != set(range(E)):
                order = sorted(range(E), key=lambda e: (-float(rec[e]), e))
            else:
                order = [int(e) for e in rec]
        if order is None:
            # Auxiliary-loss-free routing heuristic: over-selected (naturally hot) experts receive
            # negative `e_score_correction_bias` during training to damp their routing rate.
            bias = src.load_router_bias(L)
            if bias is not None and bias.numel() == E:
                order = [int(i) for i in torch.argsort(bias, descending=False).tolist()]
            else:
                order = list(range(E))
        hot_set = set(order[:k_hot])
        t1 = [int(hot_tier) if e in hot_set else int(cold_tier) for e in range(E)]
        t2 = list(t1)
        code_bpw = sum(2.0 + 0.5 * t for t in t1) / float(E)
        eff_bpw = code_bpw + sc_bpw
        tot_code_bits += sum(2.0 + 0.5 * t for t in t1)
        tot_slots += E
        alloc_layers[str(L)] = {
            "code_bpw": round(code_bpw, 4),
            "eff_bpw": round(eff_bpw, 4),
            "hot_count": k_hot,
            "pred_snr_db": None,
            "tier_fc1": t1,
            "tier_fc2": t2,
        }

    mean_code_bpw = tot_code_bits / max(tot_slots, 1)
    mean_eff_bpw = mean_code_bpw + sc_bpw
    total_params = len(target_layers) * E * (
        (2 * spec.intermediate_size if spec.gated else spec.intermediate_size) * spec.hidden_size
        + spec.hidden_size * spec.intermediate_size
    )
    est_gb = total_params * mean_eff_bpw / 8.0 / 1e9
    est_gib = total_params * mean_eff_bpw / 8.0 / (1024.0 ** 3)
    sfx = "_trellis_v3" if codec == "trellis_l14_v3" else ("_trellis" if codec == "trellis_l14" else "")
    out_path = Path(work_dir) / f"allocation_{mean_eff_bpw:.2f}bpw_hotcold{sfx}.json"
    out_path.write_text(json.dumps({
        "model_arch": spec.model_arch,
        "codec": codec,
        "target_eff_bpw": round(mean_eff_bpw, 5),
        "uniform_prior": 0.0,
        "real_code_bpw": round(mean_code_bpw, 5),
        "scale_bpw": round(sc_bpw, 5),
        "real_eff_bpw": round(mean_eff_bpw, 5),
        "est_moe_gb": round(est_gb, 3),
        "est_moe_gib": round(est_gib, 3),
        "hot_tier": int(hot_tier),
        "cold_tier": int(cold_tier),
        "hot_count": int(hot_count),
        "critical_layers": sorted(crit_set),
        "critical_hot_count": crit_n,
        "layers": alloc_layers,
    }, indent=2))
    print(
        f"Saved Hot/Cold allocation (hot=T{hot_tier} x{hot_count}, cold=T{cold_tier}, "
        f"{mean_eff_bpw:.3f} eff bpw, {est_gb:.2f} GB / {est_gib:.2f} GiB MoE, codec={codec}) -> {out_path}",
        flush=True,
    )
    return out_path


@torch.no_grad()
def run_stage2_encode_datafree(
    source_dir: str | Path,
    alloc_json: str | Path,
    output_dir: str | Path,
    *,
    non_moe_dir: str | Path | None = None,
    layers: list[int] | None = None,
    codec: str = "trellis_l14_v3",
    verify_tokens: int = 32,
    device: torch.device | str = "cuda:0",
    dspark: bool = False,
) -> Path:
    """Data-free Hadamard + Trellis-L14 v3 encoder (zero activation capture required!).

    Uses closed-form per-row L2 optimal FP16 scale refit on Hadamard-rotated weights and runs
    immediate synthetic GPU runtime SNR self-verification on every just-written `.lex4` layer.
    Ideal for 500B+ MoEs (e.g. DeepSeek-V4.1-Flash-1214) that cannot fit uncompressed on 1x 128 GB GPU.
    """
    assert codec in ("trellis_l14_v3", "trellis_l14"), f"Data-free encode expects trellis_l14_v3 or trellis_l14, got {codec}"
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = parse_moe_model_spec(source_dir, fallback_dir=non_moe_dir, dspark=dspark)
    alloc = json.loads(Path(alloc_json).read_text())
    target_layers = layers if layers is not None else spec.moe_layers
    src = UniversalMoESource(source_dir, spec, non_moe_dir=non_moe_dir, dspark=dspark)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_v3 = (codec == "trellis_l14_v3")
    if is_v3:
        g_bf16_u16, g_f32 = build_trellis_v3_lut(dev)
        g_u16_np = g_bf16_u16.cpu().numpy()
        cbs_blob = {tid: (g_u16_np, 1.0) for tid in range(7)}
    else:
        g_u8, g_f32, g_scale = build_trellis_l14_lut(dev)
        g_u8_np = g_u8.cpu().numpy()
        cbs_blob = {tid: (g_u8_np, g_scale) for tid in range(5)}

    H128 = make_hadamard_128(dev, torch.float32)
    E, H, I = spec.num_experts, spec.hidden_size, spec.intermediate_size
    fc1_n = (2 * I) if spec.gated else I
    ws_eval = LexiconV4Workspace(H, I, E, spec.top_k, dev, gated=spec.gated, init_max_tokens=max(64, verify_tokens))

    manifest_name = "dspark-lex4-manifest.json" if dspark else "lex4-manifest.json"
    layer_fname = (lambda l: f"dspark-layer-{l}.lex4") if dspark else (lambda l: f"lex4-layer-{l:05d}.lex4")
    manifest_path = out_dir / manifest_name
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema": "lexicon_v4",
        "version": 3 if is_v3 else 2,
        "codec": codec,
        "encoder_recipe": {
            "version": "4.5_datafree_trellis_l14_v3" if is_v3 else "4.5_datafree_trellis_l14",
            "codec": codec,
            "datafree": True,
            "l2_row_refit": True,
        },
        "geometry": asdict(spec),
        "target_eff_bpw": alloc["target_eff_bpw"],
        "real_eff_bpw": alloc["real_eff_bpw"],
        "group_size": 0,
        "scale_dtype": "float16",
        "layers": {},
    }

    print(
        f"[Stage2-DataFree] codec={codec} | {len(target_layers)} layers x {E} experts (H={H}, I={I}) -> {out_dir}",
        flush=True,
    )
    from concurrent.futures import ThreadPoolExecutor

    todo_layers = [
        L for L in target_layers
        if not ((out_dir / layer_fname(L)).exists() and str(L) in manifest["layers"])
    ]
    for L in target_layers:
        if L not in todo_layers:
            print(f"[Stage2-DataFree] L{L:02d}: {layer_fname(L)} exists -> skip", flush=True)

    def _load_one_layer(L_id: int):
        raw = src.try_load_layer_raw_mxfp4(L_id)
        if raw is not None:
            return ("mxfp4", raw)
        return ("bf16", src.load_layer_weights(L_id, dev))

    def _get_expert_f32(payload_kind: str, payload_obj, ei: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if payload_kind == "mxfp4":
            wg = dequant_mxfp4_block32(payload_obj["gw"][ei].to(dev, non_blocking=True), payload_obj["gs"][ei].to(dev, non_blocking=True)).float()
            wu = dequant_mxfp4_block32(payload_obj["uw"][ei].to(dev, non_blocking=True), payload_obj["us"][ei].to(dev, non_blocking=True)).float()
            wd = dequant_mxfp4_block32(payload_obj["dw"][ei].to(dev, non_blocking=True), payload_obj["ds"][ei].to(dev, non_blocking=True)).float()
            return wg, wu, wd
        gate_w, up_w, down_w = payload_obj
        return (
            gate_w[ei].to(dev, dtype=torch.float32),
            up_w[ei].to(dev, dtype=torch.float32),
            down_w[ei].to(dev, dtype=torch.float32),
        )

    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
        next_fut = prefetch_pool.submit(_load_one_layer, todo_layers[0]) if todo_layers else None
        for li, L in enumerate(todo_layers):
            fname = layer_fname(L)
            fpath = out_dir / fname
            tL = time.perf_counter()
            l_alloc = alloc["layers"][str(L)]
            tier_fc1 = [int(t) for t in l_alloc["tier_fc1"]]
            tier_fc2 = [int(t) for t in l_alloc["tier_fc2"]]

            assert next_fut is not None
            payload_kind, payload_obj = next_fut.result()
            if li + 1 < len(todo_layers):
                next_fut = prefetch_pool.submit(_load_one_layer, todo_layers[li + 1])
            else:
                next_fut = None

            s_in, s_mid = make_layer_signs(L, H, I, dev)

            # Build a small synthetic reference batch before freeing layer weights
            ref_tuple = None
            if verify_tokens > 0:
                gen = torch.Generator(device=dev).manual_seed(202600 + L)
                xv = torch.randn((verify_tokens, H), generator=gen, device=dev, dtype=torch.bfloat16)
                idsv = torch.randint(0, E, (verify_tokens, spec.top_k), generator=gen, device=dev, dtype=torch.int32)
                wv = torch.full((verify_tokens, spec.top_k), spec.routed_scaling_factor / spec.top_k, device=dev, dtype=torch.float32)
                y_ref = torch.zeros((verify_tokens, H), device=dev, dtype=torch.float32)
                lim = float(spec.swiglu_limit or 0.0)
                uniq_e = sorted({int(x) for x in idsv.reshape(-1).tolist()})
                e_cache = {ei: _get_expert_f32(payload_kind, payload_obj, ei) for ei in uniq_e}
                for ti in range(verify_tokens):
                    x1 = xv[ti:ti+1].float()
                    for ki in range(spec.top_k):
                        ei = int(idsv[ti, ki].item())
                        wg_e, wu_e, wd_e = e_cache[ei]
                        g = x1 @ wg_e.t()
                        u = x1 @ wu_e.t()
                        if lim > 0.0:
                            g = g.clamp(max=lim)
                            u = u.clamp(min=-lim, max=lim)
                        mid = F.silu(g) * u
                        y_ref[ti:ti+1] += wv[ti, ki] * (mid @ wd_e.t())
                del e_cache
                ref_tuple = (xv, idsv, wv, y_ref)

            expert_blobs: list[tuple[int, int, bytes]] = []
            for e in range(E):
                t1, t2 = tier_fc1[e], tier_fc2[e]
                wg_e, wu_e, wd_e = _get_expert_f32(payload_kind, payload_obj, e)
                W_fc1 = torch.cat([wg_e, wu_e], dim=0)
                del wg_e, wu_e
                W_fc1_r = apply_rht128(W_fc1, H128, s_in)
                del W_fc1
                if is_v3:
                    _, p0_1, sc1 = ldlq_quantize_trellis_v3(W_fc1_r, t1, g_f32)
                else:
                    _, p0_1, sc1 = ldlq_quantize_trellis_l14(W_fc1_r, t1, g_f32)
                b1 = serialize_matrix_payload(fc1_n, H, t1, p0_1.cpu().numpy(), None, None, sc1.cpu().numpy(), group_size=0, scale_bytes=2, codec=codec)

                W_fc2_r = apply_rht128(wd_e, H128, s_mid)
                del wd_e
                if is_v3:
                    _, p0_2, sc2 = ldlq_quantize_trellis_v3(W_fc2_r, t2, g_f32)
                else:
                    _, p0_2, sc2 = ldlq_quantize_trellis_l14(W_fc2_r, t2, g_f32)
                b2 = serialize_matrix_payload(H, I, t2, p0_2.cpu().numpy(), None, None, sc2.cpu().numpy(), group_size=0, scale_bytes=2, codec=codec)
                expert_blobs.append((t1, t2, b1 + b2))

            del payload_obj
            torch.cuda.empty_cache()

            info = write_v4_layer(
                str(fpath),
                model_arch=spec.model_arch,
                layer_index=L,
                hidden_size=H,
                intermediate_size=I,
                num_experts=E,
                top_k=spec.top_k,
                activation=spec.activation,
                swiglu_limit=spec.swiglu_limit,
                gated=spec.gated,
                group_size=0,
                scale_dtype="float16",
                s_in=s_in.cpu().numpy().astype(np.int8),
                s_mid=s_mid.cpu().numpy().astype(np.int8),
                codebooks_blob=cbs_blob,
                expert_blobs=expert_blobs,
                codec=codec,
            )

            eval_metrics = None
            if ref_tuple is not None:
                xv, idsv, wv, y_ref = ref_tuple
                rt_layer = LexiconV4MoELayer.from_file(fpath, dev, tp_size=1, tp_rank=0)
                y_rt = torch.empty_like(xv)
                rt_layer.forward(xv, idsv, wv, y_rt, ws_eval)
                torch.cuda.synchronize(dev)
                diff = y_rt.float() - y_ref
                mse = diff.pow(2).mean().item()
                sig = y_ref.pow(2).mean().item()
                snr = 10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-12))
                cos = F.cosine_similarity(y_rt.float(), y_ref, dim=-1).mean().item()
                eval_metrics = {"rt_snr_db": round(snr, 2), "rt_cos": round(cos, 5)}
                del rt_layer, ref_tuple
                torch.cuda.empty_cache()

            dt = time.perf_counter() - tL
            manifest["layers"][str(L)] = {
                "file": fname,
                "total_bytes": info["total_bytes"],
                "eff_bpw": l_alloc["eff_bpw"],
                "eval_runtime": eval_metrics,
                "encode_s": round(dt, 1),
            }
            tmp_m = manifest_path.with_suffix(".json.tmp")
            tmp_m.write_text(json.dumps(manifest, indent=2))
            os.replace(tmp_m, manifest_path)
            ev_s = f" | GPU-RT SNR={eval_metrics['rt_snr_db']:.2f}dB Cos={eval_metrics['rt_cos']:.5f}" if eval_metrics else ""
            print(
                f"[Stage2-DataFree] L{L:02d} ({li+1:2d}/{len(todo_layers)}): {dt:5.1f}s | "
                f"{info['total_bytes']/1e9:.2f} GB ({l_alloc['eff_bpw']:.3f} bpw){ev_s}",
                flush=True,
            )

    total_gb = sum(v["total_bytes"] for v in manifest["layers"].values()) / 1e9
    print(
        f"[Stage2-DataFree] DONE! {len(manifest['layers'])} layers -> {out_dir} "
        f"({total_gb:.2f} GB MoE on disk, elapsed {(time.perf_counter() - t_all)/60:.1f} min).",
        flush=True,
    )
    return manifest_path


@torch.no_grad()
def run_stage2_encode(
    source_dir: str | Path,
    capture_dir: str | Path | list[str | Path],
    alloc_json: str | Path,
    output_dir: str | Path,
    *,
    non_moe_dir: str | Path | None = None,
    layers: list[int] | None = None,
    calib_tokens: int = 32768,
    eval_heldout_tokens: int = 2048,
    base_damp: float = 0.30,
    boundary_damp: float | None = 0.10,
    cold_damp: float = 0.50,
    bos_clip_mult: float = 3.0,
    down_shift: bool = True,
    codec: str = "symvq",
    dspark: bool = False,
    device: torch.device | str = "cuda:0",
) -> Path:
    """Stage 2: Exact block-LDL encode directly to `.lex4` (v1 SymVQ or v2 Trellis-L14) + multi-domain GPU self-verify!"""
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = parse_moe_model_spec(source_dir, fallback_dir=non_moe_dir)
    alloc = json.loads(Path(alloc_json).read_text())
    target_layers = layers if layers is not None else spec.moe_layers
    dom_specs = parse_capture_dirs(capture_dir)
    src = UniversalMoESource(source_dir, spec, non_moe_dir=non_moe_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_trellis_v3 = (codec == "trellis_l14_v3")
    is_trellis_v2 = (codec == "trellis_l14")
    is_trellis = is_trellis_v2 or is_trellis_v3
    if is_trellis_v3:
        g_bf16_u16, g_f32 = build_trellis_v3_lut(dev)
        g_u16_np = g_bf16_u16.cpu().numpy()
        cbs_blob = {tid: (g_u16_np, 1.0) for tid in range(7)}
        codecs = None
    elif is_trellis_v2:
        g_u8, g_f32, g_scale = build_trellis_l14_lut(dev)
        g_u8_np = g_u8.cpu().numpy()
        cbs_blob = {tid: (g_u8_np, g_scale) for tid in range(5)}
        codecs = None
    else:
        codecs = build_all_codecs(dev)
        cbs_blob = {tid: (c.cb_u8.cpu().numpy(), c.cb_scale) for tid, c in codecs.items()}
        g_f32 = None

    H128 = make_hadamard_128(dev, torch.float32)
    H128_t = H128.t().contiguous()
    E, H, I = spec.num_experts, spec.hidden_size, spec.intermediate_size
    fc1_n = (2 * I) if spec.gated else I
    ws_eval = LexiconV4Workspace(H, I, E, spec.top_k, dev, gated=spec.gated, init_max_tokens=256)
    first_moe, last_moe = spec.moe_layers[0], spec.moe_layers[-1]

    ver_num = 3 if is_trellis_v3 else (2 if is_trellis_v2 else 1)
    rec_ver = "4.4_trellis_l14_v3" if is_trellis_v3 else ("4.2_trellis_l14" if is_trellis_v2 else "4.1_multidomain_e2e")
    manifest_name = "dspark-lex4-manifest.json" if dspark else "lex4-manifest.json"
    layer_fname = (lambda l: f"dspark-layer-{l}.lex4") if dspark else (lambda l: f"lex4-layer-{l:05d}.lex4")
    manifest_path = out_dir / manifest_name
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema": "lexicon_v4",
        "version": ver_num,
        "codec": codec,
        "encoder_recipe": {
            "version": rec_ver,
            "codec": codec,
            "domains": [lbl for lbl, _ in dom_specs],
            "calib_tokens_per_domain": int(calib_tokens),
            "base_damp": float(base_damp),
            "boundary_damp": float(boundary_damp) if boundary_damp is not None else float(base_damp),
            "cold_damp": float(cold_damp),
            "bos_clip_mult": float(bos_clip_mult),
            "down_shift": bool(down_shift),
            "uniform_prior": alloc.get("uniform_prior"),
        },
        "geometry": asdict(spec),
        "target_eff_bpw": alloc["target_eff_bpw"],
        "real_eff_bpw": alloc["real_eff_bpw"],
        "group_size": 0,
        "scale_dtype": "float16",
        "layers": {},
    }

    print(
        f"[Stage2] codec={codec} | Domains={[lbl for lbl, _ in dom_specs]} | calib_tokens/domain={calib_tokens} | "
        f"base_damp={base_damp} boundary_damp={boundary_damp} cold_damp={cold_damp} "
        f"bos_clip={bos_clip_mult}x down_shift={down_shift}",
        flush=True,
    )
    from concurrent.futures import ThreadPoolExecutor

    def _load_one_layer_s2(L_id: int):
        raw = src.try_load_layer_raw_mxfp4(L_id)
        if raw is not None:
            return ("mxfp4", raw)
        return ("bf16", src.load_layer_weights(L_id, dev))

    def _get_expert_bf16_s2(payload_kind: str, payload_obj, ei: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if payload_kind == "mxfp4":
            wg = dequant_mxfp4_block32(payload_obj["gw"][ei].to(dev, non_blocking=True), payload_obj["gs"][ei].to(dev, non_blocking=True)).to(torch.bfloat16)
            wu = dequant_mxfp4_block32(payload_obj["uw"][ei].to(dev, non_blocking=True), payload_obj["us"][ei].to(dev, non_blocking=True)).to(torch.bfloat16)
            wd = dequant_mxfp4_block32(payload_obj["dw"][ei].to(dev, non_blocking=True), payload_obj["ds"][ei].to(dev, non_blocking=True)).to(torch.bfloat16)
            return wg, wu, wd
        gw, uw, dw = payload_obj
        return gw[ei].to(dev), uw[ei].to(dev), dw[ei].to(dev)

    todo_layers = [
        L for L in target_layers
        if not ((out_dir / f"lex4-layer-{L:05d}.lex4").exists() and str(L) in manifest["layers"])
    ]
    for L in target_layers:
        if L not in todo_layers:
            print(f"[Stage2] L{L:02d}: lex4-layer-{L:05d}.lex4 exists -> skip", flush=True)

    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
      next_fut = prefetch_pool.submit(_load_one_layer_s2, todo_layers[0]) if todo_layers else None
      for li, L in enumerate(todo_layers):
        fname = f"lex4-layer-{L:05d}.lex4"
        fpath = out_dir / fname

        tL = time.perf_counter()
        l_alloc = alloc["layers"][str(L)]
        tier_fc1 = [int(t) for t in l_alloc["tier_fc1"]]
        tier_fc2 = [int(t) for t in l_alloc["tier_fc2"]]

        assert next_fut is not None
        payload_kind, payload_obj = next_fut.result()
        if li + 1 < len(todo_layers):
            next_fut = prefetch_pool.submit(_load_one_layer_s2, todo_layers[li + 1])
        else:
            next_fut = None
        bias = src.load_router_bias(L)
        s_in, s_mid = make_layer_signs(L, H, I, dev)

        dom_batches = []
        H_in_global = torch.zeros((H, H), dtype=torch.float32, device=dev)
        inv_D = 1.0 / float(len(dom_specs))
        for lbl, cpath in dom_specs:
            x_cal, lg_cal = load_captured_tokens(cpath, "calib", L, calib_tokens, stratified=True)
            ids_c, w_c = route_tokens(lg_cal, bias, spec)
            s_t, s_w, bounds, _ = group_tokens_by_expert(ids_c.numpy(), w_c.numpy(), E)
            x_gpu = x_cal.to(dev)
            Hd = torch.zeros((H, H), dtype=torch.float32, device=dev)
            for off in range(0, len(x_gpu), 4096):
                xr = apply_rht128(x_gpu[off:off + 4096], H128, s_in)
                Hd.addmm_(xr.t(), xr)
            H_in_global.add_(Hd, alpha=inv_D / float(len(x_gpu)))
            dom_batches.append((x_gpu, s_t, s_w, bounds))

        # Reference eval on stratified heldout tokens for EVERY domain BEFORE dropping weights!
        heldout_refs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if eval_heldout_tokens > 0:
            for lbl, cpath in dom_specs:
                try:
                    xv, lgv = load_captured_tokens(cpath, "heldout", L, eval_heldout_tokens, stratified=True)
                    idsv, wv = route_tokens(lgv, bias, spec)
                    xv_gpu = xv.to(dev, dtype=torch.bfloat16)
                    y_ref = torch.zeros((len(xv), H), dtype=torch.float32, device=dev)
                    sv_t, sv_w, bv, _ = group_tokens_by_expert(idsv.numpy(), wv.numpy(), E)
                    for e in range(E):
                        ti_np = sv_t[bv[e]:bv[e + 1]]
                        if len(ti_np) == 0:
                            continue
                        ti = torch.from_numpy(ti_np).to(dev, dtype=torch.long)
                        wt = torch.from_numpy(sv_w[bv[e]:bv[e + 1]]).to(dev, dtype=torch.float32).unsqueeze(1)
                        xe = xv_gpu.index_select(0, ti)
                        wg_h, wu_h, wd_h = _get_expert_bf16_s2(payload_kind, payload_obj, e)
                        g_r = F.linear(xe, wg_h).float()
                        u_r = F.linear(xe, wu_h).float()
                        if spec.swiglu_limit is not None and spec.swiglu_limit > 0.0:
                            g_r = g_r.clamp(max=spec.swiglu_limit)
                            u_r = u_r.clamp(min=-spec.swiglu_limit, max=spec.swiglu_limit)
                        mid_r = (F.silu(g_r) * u_r).to(torch.bfloat16)
                        ye = F.linear(mid_r, wd_h).float() * wt
                        y_ref.index_add_(0, ti, ye)
                    heldout_refs[lbl] = (xv_gpu, idsv.to(dev), wv.to(dev), y_ref)
                except FileNotFoundError:
                    pass

        layer_base_damp = (
            float(boundary_damp)
            if (boundary_damp is not None and (L == first_moe or L == last_moe))
            else float(base_damp)
        )
        expert_blobs: list[tuple[int, int, bytes]] = []
        for e in range(E):
            t1, t2 = tier_fc1[e], tier_fc2[e]

            wg, wu, wd = _get_expert_bf16_s2(payload_kind, payload_obj, e)
            H_in_e, He_mid, H_in_ref, H_mid_ref, d_in, d_mid, _, _ = compute_expert_hessians_multidomain(
                dom_batches, e, wg, wu, wd, H_in_global, H128, s_in, s_mid, spec.swiglu_limit, dev,
                base_damp=layer_base_damp, cold_damp=cold_damp, bos_clip_mult=bos_clip_mult, keep_dom_data=False,
            )
            W_gu = torch.cat([apply_rht128(wg, H128, s_in), apply_rht128(wu, H128, s_in)], dim=0)
            Wd_r = apply_rht128(wd, H128, s_mid)

            if is_trellis:
                L_in = precompute_ldlq_L(H_in_e, blk=128, damp_rel=d_in)
                if is_trellis_v3:
                    Q_gu, p0_1, sc1 = ldlq_quantize_trellis_v3(
                        W_gu, t1, g_f32, L_unit_cached=L_in, refit_H=H_in_ref,
                    )
                else:
                    Q_gu, p0_1, sc1 = ldlq_quantize_trellis_l14(
                        W_gu, t1, g_f32, L_unit_cached=L_in, refit_H=H_in_ref,
                    )
                if down_shift:
                    wg_q = inv_rht128(Q_gu[:I], H128_t, s_in)
                    wu_q = inv_rht128(Q_gu[I:], H128_t, s_in)
                    Wd_tgt, He_mid_use, H_mid_ref_use, d_mid_use = compute_shifted_down_target_and_hessian(
                        dom_batches, e, wg, wu, wg_q, wu_q, Wd_r, H128, s_mid, spec.swiglu_limit, dev,
                        base_damp=layer_base_damp, cold_damp=cold_damp, bos_clip_mult=bos_clip_mult,
                    )
                else:
                    Wd_tgt, He_mid_use, H_mid_ref_use, d_mid_use = Wd_r, He_mid, H_mid_ref, d_mid
                L_md = precompute_ldlq_L(He_mid_use, blk=128, damp_rel=d_mid_use)
                if is_trellis_v3:
                    _, p0_2, sc2 = ldlq_quantize_trellis_v3(
                        Wd_tgt, t2, g_f32, L_unit_cached=L_md, refit_H=H_mid_ref_use,
                    )
                else:
                    _, p0_2, sc2 = ldlq_quantize_trellis_l14(
                        Wd_tgt, t2, g_f32, L_unit_cached=L_md, refit_H=H_mid_ref_use,
                    )
                b1 = serialize_matrix_payload(fc1_n, H, t1, p0_1, None, None, sc1, group_size=0, scale_bytes=2, codec=codec)
                b2 = serialize_matrix_payload(H, I, t2, p0_2, None, None, sc2, group_size=0, scale_bytes=2, codec=codec)
            else:
                c1, c2 = codecs[t1], codecs[t2]
                blk1, blk2 = max(4, c1.dim), max(4, c2.dim)
                L_in = precompute_ldlq_L(H_in_e, blk=blk1, damp_rel=d_in)
                Q_gu, _, idx1, sgn1, sc1 = ldlq_quantize_matrix(
                    W_gu, None, c1.encode_decode_full, vec_dim=c1.dim, ldlq_block=blk1, group_size=H,
                    scale_dtype="fp16", L_unit_cached=L_in, refit_H=H_in_ref, return_codes=True,
                )
                if down_shift:
                    wg_q = inv_rht128(Q_gu[:I], H128_t, s_in)
                    wu_q = inv_rht128(Q_gu[I:], H128_t, s_in)
                    Wd_tgt, He_mid_use, H_mid_ref_use, d_mid_use = compute_shifted_down_target_and_hessian(
                        dom_batches, e, wg, wu, wg_q, wu_q, Wd_r, H128, s_mid, spec.swiglu_limit, dev,
                        base_damp=layer_base_damp, cold_damp=cold_damp, bos_clip_mult=bos_clip_mult,
                    )
                else:
                    Wd_tgt, He_mid_use, H_mid_ref_use, d_mid_use = Wd_r, He_mid, H_mid_ref, d_mid
                L_md = precompute_ldlq_L(He_mid_use, blk=blk2, damp_rel=d_mid_use)
                _, _, idx2, sgn2, sc2 = ldlq_quantize_matrix(
                    Wd_tgt, None, c2.encode_decode_full, vec_dim=c2.dim, ldlq_block=blk2, group_size=I,
                    scale_dtype="fp16", L_unit_cached=L_md, refit_H=H_mid_ref_use, return_codes=True,
                )
                p0_1, p1_1, p2_1 = pack_tier_planes(t1, idx1, sgn1)
                p0_2, p1_2, p2_2 = pack_tier_planes(t2, idx2, sgn2)
                b1 = serialize_matrix_payload(fc1_n, H, t1, p0_1, p1_1, p2_1, sc1, group_size=0, scale_bytes=2, codec="symvq")
                b2 = serialize_matrix_payload(H, I, t2, p0_2, p1_2, p2_2, sc2, group_size=0, scale_bytes=2, codec="symvq")
            expert_blobs.append((t1, t2, b1 + b2))

        del dom_batches
        torch.cuda.empty_cache()

        info = write_v4_layer(
            str(fpath),
            model_arch=spec.model_arch,
            layer_index=L,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            top_k=spec.top_k,
            activation=spec.activation,
            swiglu_limit=spec.swiglu_limit,
            gated=spec.gated,
            group_size=0,
            scale_dtype="float16",
            s_in=s_in.cpu().numpy().astype(np.int8),
            s_mid=s_mid.cpu().numpy().astype(np.int8),
            codebooks_blob=cbs_blob,
            expert_blobs=expert_blobs,
            codec=codec,
        )

        # Immediate GPU runtime self-check on the just-written .lex4 file across ALL domains!
        eval_metrics = None
        if heldout_refs:
            rt_layer = LexiconV4MoELayer.from_file(fpath, dev, tp_size=1, tp_rank=0)
            by_dom: dict[str, dict[str, float]] = {}
            for lbl, (xv_gpu, idsv_gpu, wv_gpu, y_ref) in heldout_refs.items():
                y_rt = torch.empty_like(xv_gpu)
                rt_layer.forward(xv_gpu, idsv_gpu, wv_gpu, y_rt, ws_eval)
                torch.cuda.synchronize(dev)
                diff = y_rt.float() - y_ref
                mse = diff.pow(2).mean().item()
                sig = y_ref.pow(2).mean().item()
                snr = 10.0 * math.log10(max(sig, 1e-12) / max(mse, 1e-12))
                yn = y_ref.norm(dim=-1)
                mask99 = yn <= torch.quantile(yn, 0.99)
                c99_sig = y_ref[mask99].pow(2).sum().item()
                c99_err = diff[mask99].pow(2).sum().item()
                c99_snr = 10.0 * math.log10(max(c99_sig, 1e-12) / max(c99_err, 1e-12))
                cos = F.cosine_similarity(y_rt.float(), y_ref, dim=-1).mean().item()
                by_dom[lbl] = {
                    "rt_snr_db": round(snr, 2),
                    "rt_clean99_snr_db": round(c99_snr, 2),
                    "rt_rel_l2_pct": round(100.0 * math.sqrt(mse / max(sig, 1e-12)), 2),
                    "rt_cos": round(cos, 5),
                }
            eval_metrics = by_dom if len(by_dom) > 1 else next(iter(by_dom.values()))
            del rt_layer, heldout_refs
            torch.cuda.empty_cache()

        dt = time.perf_counter() - tL
        manifest["layers"][str(L)] = {
            "file": fname,
            "total_bytes": info["total_bytes"],
            "eff_bpw": l_alloc["eff_bpw"],
            "eval_runtime": eval_metrics,
            "encode_s": round(dt, 1),
        }
        tmp_m = manifest_path.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp_m, manifest_path)
        if eval_metrics:
            if "rt_snr_db" in eval_metrics:
                ev_s = f" | GPU-RT clean99={eval_metrics['rt_clean99_snr_db']:5.2f}dB (glob={eval_metrics['rt_snr_db']:5.2f}) Cos={eval_metrics['rt_cos']:.5f}"
            else:
                ev_s = " | GPU-RT " + " ".join(
                    f"{k}:c99={v['rt_clean99_snr_db']:5.2f}dB(cos={v['rt_cos']:.4f})" for k, v in eval_metrics.items()
                )
        else:
            ev_s = ""
        print(
            f"[Stage2] L{L:02d} ({li+1:2d}/{len(target_layers)}): {dt:5.1f}s | "
            f"{info['total_bytes']/1e9:.2f} GB ({l_alloc['eff_bpw']:.3f} bpw){ev_s}",
            flush=True,
        )

    # Link/copy non-MoE checkpoint files (config, tokenizer, dense/attn safetensors) into output_dir
    if non_moe_dir is not None:
        nm = Path(non_moe_dir)
        for item in sorted(nm.iterdir()):
            if item.name.startswith("exl3-") or item.name in ("pack.json", "lex4-manifest.json"):
                continue
            dst = out_dir / item.name
            if dst.exists():
                continue
            try:
                os.link(item, dst)
            except OSError:
                shutil.copy2(item, dst)

    total_gb = sum(v["total_bytes"] for v in manifest["layers"].values()) / 1e9
    print(
        f"[Stage2] DONE! {len(manifest['layers'])} layers -> {out_dir} "
        f"({total_gb:.2f} GB MoE on disk, elapsed {(time.perf_counter() - t_all)/60:.1f} min).",
        flush=True,
    )
    return manifest_path


def _parse_layers_arg(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m lex4.engine.encoder", description="Lex4 universal MoE `.lex4` encoder")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1", help="Stage 1: cross-layer multi-domain exact E2E SwiGLU sensitivity")
    p1.add_argument("--source-dir", required=True)
    p1.add_argument("--capture-dir", required=True, help="Single dir or comma-separated `label=path,...`")
    p1.add_argument("--work-dir", required=True)
    p1.add_argument("--non-moe-dir", default=None)
    p1.add_argument("--layers", default=None, help="Optional subset e.g. `0-3,39`")
    p1.add_argument("--calib-tokens", type=int, default=24576)
    p1.add_argument("--base-damp", type=float, default=0.15)
    p1.add_argument("--cold-damp", type=float, default=0.50)
    p1.add_argument("--bos-clip-mult", type=float, default=3.0)
    p1.add_argument("--device", default="cuda:0")

    pa = sub.add_parser("allocate", help="Global convex RD allocation across all layers x experts")
    pa.add_argument("--source-dir", required=True)
    pa.add_argument("--work-dir", required=True)
    pa.add_argument("--target-bpw", type=float, required=True)
    pa.add_argument("--non-moe-dir", default=None)
    pa.add_argument("--layers", default=None)
    pa.add_argument("--uniform-prior", type=float, default=0.35)
    pa.add_argument("--min-tier", type=int, default=0)
    pa.add_argument("--max-tier", type=int, default=None)
    pa.add_argument("--codec", choices=("trellis_l14_v3", "trellis_l14", "symvq"), default="trellis_l14")

    pu = sub.add_parser("uniform", help="Emit uniform-tier allocation JSON (skips Stage 1)")
    pu.add_argument("--source-dir", required=True)
    pu.add_argument("--work-dir", required=True)
    pu.add_argument("--tier", type=int, default=4, choices=(0, 1, 2, 3, 4, 5, 6))
    pu.add_argument("--non-moe-dir", default=None)
    pu.add_argument("--layers", default=None)
    pu.add_argument("--codec", choices=("trellis_l14_v3", "trellis_l14", "symvq"), default="trellis_l14")
    pu.add_argument("--dspark", action="store_true", help="Target DSpark draft MoE layers (mtp.0..2)")

    phc = sub.add_parser("hotcold", help="Emit two-zone Hot/Cold allocation JSON for NVMe-paged serving")
    phc.add_argument("--source-dir", required=True)
    phc.add_argument("--work-dir", required=True)
    phc.add_argument("--hot-tier", type=int, default=3, choices=(0, 1, 2, 3, 4, 5, 6))
    phc.add_argument("--cold-tier", type=int, default=0, choices=(0, 1, 2, 3, 4, 5, 6))
    phc.add_argument("--hot-count", type=int, default=96)
    phc.add_argument("--critical-layers", default=None, help="Comma/range list of boundary/Engram/tap layers")
    phc.add_argument("--critical-hot-count", type=int, default=None)
    phc.add_argument("--priority-json", default=None)
    phc.add_argument("--non-moe-dir", default=None)
    phc.add_argument("--layers", default=None)
    phc.add_argument("--codec", choices=("trellis_l14_v3", "trellis_l14"), default="trellis_l14_v3")

    p2df = sub.add_parser("stage2-datafree", help="Data-free Hadamard + Trellis-L14 v3 encode (no captures required)")
    p2df.add_argument("--source-dir", required=True)
    p2df.add_argument("--alloc-json", required=True)
    p2df.add_argument("--output-dir", required=True)
    p2df.add_argument("--non-moe-dir", default=None)
    p2df.add_argument("--layers", default=None)
    p2df.add_argument("--verify-tokens", type=int, default=32)
    p2df.add_argument("--codec", choices=("trellis_l14_v3", "trellis_l14"), default="trellis_l14_v3")
    p2df.add_argument("--device", default="cuda:0")
    p2df.add_argument("--dspark", action="store_true", help="Encode DSpark draft layers -> dspark-layer-{L}.lex4")

    p2 = sub.add_parser("stage2", help="Stage 2: encode `.lex4` layer files + GPU self-verify")
    p2.add_argument("--source-dir", required=True)
    p2.add_argument("--capture-dir", required=True, help="Single dir or comma-separated `label=path,...`")
    p2.add_argument("--alloc-json", required=True)
    p2.add_argument("--output-dir", required=True)
    p2.add_argument("--non-moe-dir", default=None)
    p2.add_argument("--layers", default=None)
    p2.add_argument("--calib-tokens", type=int, default=32768)
    p2.add_argument("--eval-heldout-tokens", type=int, default=2048)
    p2.add_argument("--base-damp", type=float, default=0.30)
    p2.add_argument("--boundary-damp", type=float, default=0.10)
    p2.add_argument("--cold-damp", type=float, default=0.50)
    p2.add_argument("--bos-clip-mult", type=float, default=3.0)
    p2.add_argument("--no-down-shift", action="store_true")
    p2.add_argument("--codec", choices=("trellis_l14_v3", "trellis_l14", "symvq"), default="trellis_l14")
    p2.add_argument("--device", default="cuda:0")

    args = p.parse_args(argv)
    layers = _parse_layers_arg(args.layers)
    if args.cmd == "stage1":
        run_stage1_sensitivity(
            args.source_dir, args.capture_dir, args.work_dir,
            non_moe_dir=args.non_moe_dir, layers=layers,
            calib_tokens=args.calib_tokens, base_damp=args.base_damp,
            cold_damp=args.cold_damp, bos_clip_mult=args.bos_clip_mult,
            device=args.device,
        )
    elif args.cmd == "allocate":
        solve_global_rd_allocation(
            args.source_dir, args.work_dir, target_eff_bpw=args.target_bpw,
            layers=layers, non_moe_dir=args.non_moe_dir,
            uniform_prior=args.uniform_prior, codec=args.codec,
            min_tier=args.min_tier, max_tier=args.max_tier,
        )
    elif args.cmd == "uniform":
        make_uniform_allocation(
            args.source_dir, args.work_dir, tier=args.tier,
            layers=layers, non_moe_dir=args.non_moe_dir, codec=args.codec, dspark=args.dspark,
        )
    elif args.cmd == "hotcold":
        make_hotcold_allocation(
            args.source_dir, args.work_dir,
            hot_tier=args.hot_tier, cold_tier=args.cold_tier, hot_count=args.hot_count,
            critical_layers=_parse_layers_arg(args.critical_layers),
            critical_hot_count=args.critical_hot_count,
            priority_json=args.priority_json,
            layers=layers, non_moe_dir=args.non_moe_dir, codec=args.codec,
        )
    elif args.cmd == "stage2-datafree":
        run_stage2_encode_datafree(
            args.source_dir, args.alloc_json, args.output_dir,
            non_moe_dir=args.non_moe_dir, layers=layers,
            codec=args.codec, verify_tokens=args.verify_tokens, device=args.device, dspark=args.dspark,
        )
    elif args.cmd == "stage2":
        run_stage2_encode(
            args.source_dir, args.capture_dir, args.alloc_json, args.output_dir,
            non_moe_dir=args.non_moe_dir, layers=layers,
            calib_tokens=args.calib_tokens, eval_heldout_tokens=args.eval_heldout_tokens,
            base_damp=args.base_damp, boundary_damp=args.boundary_damp,
            cold_damp=args.cold_damp, bos_clip_mult=args.bos_clip_mult,
            down_shift=not args.no_down_shift, codec=args.codec, device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
