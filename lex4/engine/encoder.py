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
    SymVQCodec,
    build_trellis_l14_lut,
    ldlq_quantize_matrix,
    ldlq_quantize_trellis_l14,
    make_hadamard_128,
    precompute_ldlq_L,
)
from .format import TIER_SPECS, serialize_matrix_payload, write_v4_layer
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


def parse_moe_model_spec(model_dir: str | Path, fallback_dir: str | Path | None = None) -> MoEModelSpec:
    """Parse universal MoE geometry from HuggingFace `config.json` (flat or nested `text_config`)."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.exists() and fallback_dir is not None:
        cfg_path = Path(fallback_dir) / "config.json"
    cfg_raw = json.loads(cfg_path.read_text())
    cfg = cfg_raw.get("text_config", cfg_raw)
    arch = str(cfg.get("model_type") or cfg_raw.get("model_type") or "unknown_moe")
    H = int(cfg["hidden_size"])
    I = int(cfg.get("moe_intermediate_size") or cfg["intermediate_size"])
    E = int(cfg.get("n_routed_experts") or cfg.get("num_local_experts") or cfg.get("num_experts"))
    top_k = int(cfg.get("num_experts_per_tok") or cfg.get("top_k", 8))
    act = str(cfg.get("hidden_act", "silu"))
    lim = cfg.get("swiglu_limit")
    lim_f = float(lim) if lim is not None else None
    scoring = str(cfg.get("scoring_func", "softmax"))
    rscale = float(cfg.get("routed_scaling_factor", 1.0))
    norm_p = bool(cfg.get("norm_topk_prob", True))
    n_layers = int(cfg["num_hidden_layers"])

    if "mlp_layer_types" in cfg:
        moe_layers = [i for i, t in enumerate(cfg["mlp_layer_types"]) if t == "sparse"]
    else:
        first_dense = int(cfg.get("first_k_dense_replace", 0))
        freq = int(cfg.get("moe_layer_freq", 1))
        moe_layers = [i for i in range(first_dense, n_layers) if (i - first_dense) % freq == 0]

    return MoEModelSpec(
        model_arch=arch,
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


class UniversalMoESource:
    """Model-agnostic safetensors shard index & layer weight loader (supports FP8 block-128 & BF16)."""

    def __init__(self, source_dir: str | Path, spec: MoEModelSpec, non_moe_dir: str | Path | None = None):
        self.source_dir = Path(source_dir)
        self.non_moe_dir = Path(non_moe_dir) if non_moe_dir else self.source_dir
        self.spec = spec
        self.layer_shards: dict[int, list[str]] = {L: [] for L in spec.moe_layers}
        self.layer_prefix: str = "model.layers."
        self.bias_map: dict[int, tuple[str, str]] = {}
        self._index_shards()

    def _index_shards(self) -> None:
        want = set(self.spec.moe_layers)
        idx_file = self.source_dir / "model.safetensors.index.json"
        if idx_file.exists():
            wm = json.loads(idx_file.read_text()).get("weight_map", {})
            by_l: dict[int, set[str]] = {L: set() for L in want}
            for k, fname in wm.items():
                if ".layers." in k:
                    parts = k.split(".")
                    li = parts.index("layers")
                    L = int(parts[li + 1])
                    if L in want:
                        if ".mlp.experts." in k:
                            self.layer_prefix = ".".join(parts[:li + 1]) + "."
                            by_l[L].add(str(self.source_dir / fname))
                        elif k.endswith("e_score_correction_bias"):
                            self.bias_map[L] = (str(self.source_dir / fname), k)
            for L, s in by_l.items():
                self.layer_shards[L] = sorted(s)
        else:
            for f in sorted(glob.glob(str(self.source_dir / "*.safetensors"))):
                with safe_open(f, framework="pt", device="cpu") as sf:
                    hit = set()
                    for k in sf.keys():
                        if ".layers." not in k:
                            continue
                        parts = k.split(".")
                        li = parts.index("layers")
                        L = int(parts[li + 1])
                        if L not in want:
                            continue
                        if ".mlp.experts." in k:
                            self.layer_prefix = ".".join(parts[:li + 1]) + "."
                            hit.add(L)
                        elif k.endswith("e_score_correction_bias"):
                            self.bias_map[L] = (f, k)
                    for L in hit:
                        self.layer_shards[L].append(f)

        # Fallback for router bias in non_moe_dir (e.g. when source_dir only has expert shards)
        if len(self.bias_map) < len(want) and self.non_moe_dir != self.source_dir:
            nm_idx = self.non_moe_dir / "model.safetensors.index.json"
            if nm_idx.exists():
                wm = json.loads(nm_idx.read_text()).get("weight_map", {})
                for k, fname in wm.items():
                    if k.endswith("e_score_correction_bias") and ".layers." in k:
                        parts = k.split(".")
                        L = int(parts[parts.index("layers") + 1])
                        if L in want and L not in self.bias_map:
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
        pref = f"{self.layer_prefix}{layer}.mlp.experts."
        gate_w = torch.empty((E, I, H), dtype=torch.bfloat16)
        up_w = torch.empty((E, I, H), dtype=torch.bfloat16)
        down_w = torch.empty((E, H, I), dtype=torch.bfloat16)
        for f in self.layer_shards[layer]:
            with safe_open(f, framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for k in keys:
                    if not (k.startswith(pref) and k.endswith(".weight")):
                        continue
                    parts = k[len(pref):].split(".")
                    e, proj = int(parts[0]), parts[1]
                    t = sf.get_tensor(k)
                    sc_key = k + "_scale_inv"
                    if sc_key in keys and t.dtype == torch.float8_e4m3fn:
                        w = dequant_fp8_block128(
                            t.to(device, non_blocking=True),
                            sf.get_tensor(sc_key).to(device, non_blocking=True),
                        ).cpu()
                    else:
                        w = t.to(torch.bfloat16).contiguous()
                    if proj in ("gate_proj", "w1"):
                        gate_w[e] = w
                    elif proj in ("up_proj", "w3"):
                        up_w[e] = w
                    elif proj in ("down_proj", "w2"):
                        down_w[e] = w
        return gate_w, up_w, down_w


def route_tokens(logits: torch.Tensor, bias: torch.Tensor | None, spec: MoEModelSpec):
    lg = logits.float()
    if spec.scoring_func == "sigmoid":
        scores = torch.sigmoid(lg)
        biased = scores + bias.float().unsqueeze(0) if bias is not None else scores
        _, topk_ids = torch.topk(biased, k=spec.top_k, dim=-1, largest=True, sorted=False)
        topk_w = scores.gather(1, topk_ids)
        if spec.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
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
        del gate_w, up_w, down_w, dom_batches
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
) -> Path:
    """Exact O(N log N) cross-layer convex RD allocator across ALL layers x experts x {gate_up, down}.

    Supports both v4.1 SymVQ and v4.2 Trellis-L14 Gaussian R(D) curves (with uniform OOD protection prior).
    """
    spec = parse_moe_model_spec(source_dir, fallback_dir=non_moe_dir)
    target_layers = layers if layers is not None else spec.moe_layers
    sens_dir = Path(work_dir) / "sensitivity"
    sc_bpw = scale_overhead_bpw(spec.hidden_size, spec.intermediate_size, spec.gated)
    target_code_bpw = float(target_eff_bpw) - sc_bpw
    assert 2.0 <= target_code_bpw <= 4.0, f"Target code bpw {target_code_bpw:.4f} out of [2.0, 4.0]"

    E = spec.num_experts
    nL = len(target_layers)
    slots_per_expert = 3 if spec.gated else 2  # gate_up=2 slots, down=1 slot
    total_slots = nL * E * slots_per_expert
    avail_halfbit_steps = int(round((target_code_bpw - 2.0) * total_slots / 0.5))

    def _win_p98(v: np.ndarray, mult: float = 3.0) -> np.ndarray:
        p98 = float(np.percentile(v, 98.0))
        return np.minimum(v, mult * p98) if p98 > 0.0 else v

    # Build distortion table D[li, e, mi, t] (mi=0: gate_up cost=2, mi=1: down cost=1)
    D = np.zeros((nL, E, 2, 5), dtype=np.float64)
    gauss_mse = TRELLIS_L14_GAUSS_MSE if codec == "trellis_l14" else TIER_GAUSS_MSE
    ratios = np.array(gauss_mse, dtype=np.float64) / gauss_mse[1]
    # When allocating for Trellis-L14 from a SymVQ 2.50b Stage 1 probe, scale pred_snr cleanly
    codec_gain = (TRELLIS_L14_GAUSS_MSE[1] / TIER_GAUSS_MSE[1]) if codec == "trellis_l14" else 1.0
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
    choice = np.zeros((nL, E, 2), dtype=np.int32)
    costs = (2 if spec.gated else 1, 1)

    def _best_hull_move(li: int, e: int, mi: int, cur: int):
        if cur >= 4:
            return None
        c_base = costs[mi]
        best_slope, best_nxt, best_c = -1.0, -1, 0
        d_cur = D[li, e, mi, cur]
        for nxt in range(cur + 1, 5):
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
                mv = _best_hull_move(li, e, mi, 0)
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

    real_code_bpw = 2.0 + used_steps * 0.5 / float(total_slots)
    real_eff_bpw = real_code_bpw + sc_bpw

    alloc_layers: dict[str, Any] = {}
    total_params = nL * E * ((2 * spec.intermediate_size if spec.gated else spec.intermediate_size) * spec.hidden_size + spec.hidden_size * spec.intermediate_size)
    est_gb = total_params * real_eff_bpw / 8.0 / 1e9
    est_gib = total_params * real_eff_bpw / 8.0 / (1024.0 ** 3)
    print(f"\n=== GLOBAL CROSS-LAYER RD ALLOCATION ({nL} layers, target={target_eff_bpw:.4f} -> exact={real_eff_bpw:.4f} bpw, u_prior={u:.2f}, {est_gb:.2f} GB / {est_gib:.2f} GiB MoE) ===", flush=True)
    for li, L in enumerate(target_layers):
        t_gu = choice[li, :, 0].tolist()
        t_dn = choice[li, :, 1].tolist()
        c_gu = {TIER_CODE_BPW[t]: t_gu.count(t) for t in range(5)}
        c_dn = {TIER_CODE_BPW[t]: t_dn.count(t) for t in range(5)}
        l_code_bpw = (sum(TIER_CODE_BPW[t] * costs[0] for t in t_gu) + sum(TIER_CODE_BPW[t] * costs[1] for t in t_dn)) / float(E * slots_per_expert)
        l_err = float(sum(D[li, e, 0, t_gu[e]] + D[li, e, 1, t_dn[e]] for e in range(E)))
        l_snr = -10.0 * math.log10(max(l_err, 1e-12))
        alloc_layers[str(L)] = {
            "code_bpw": round(l_code_bpw, 4),
            "eff_bpw": round(l_code_bpw + sc_bpw, 4),
            "pred_snr_db": round(l_snr, 2),
            "tier_fc1": t_gu,
            "tier_fc2": t_dn,
        }
        print(
            f"  L{L:02d}: {l_code_bpw + sc_bpw:.3f} bpw (pred {l_snr:5.2f} dB) | "
            f"gu=[{c_gu[2.0]:3d},{c_gu[2.5]:2d},{c_gu[3.0]:3d},{c_gu[3.5]:3d},{c_gu[4.0]:2d}] "
            f"dn=[{c_dn[2.0]:3d},{c_dn[2.5]:2d},{c_dn[3.0]:3d},{c_dn[3.5]:3d},{c_dn[4.0]:2d}]",
            flush=True,
        )

    sfx = "_trellis" if codec == "trellis_l14" else ""
    out_path = Path(work_dir) / f"allocation_{target_eff_bpw:.2f}bpw{sfx}.json"
    out_path.write_text(json.dumps({
        "model_arch": spec.model_arch,
        "codec": codec,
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
    codec: str = "symvq",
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

    is_trellis = (codec == "trellis_l14")
    if is_trellis:
        g_u8, g_f32, g_scale = build_trellis_l14_lut(dev)
        g_u8_np = g_u8.cpu().numpy()
        cbs_blob = {tid: (g_u8_np, g_scale) for tid in range(5)}
        codecs = None
    else:
        codecs = build_all_codecs(dev)
        cbs_blob = {tid: (c.cb_u8.cpu().numpy(), c.cb_scale) for tid, c in codecs.items()}
        g_f32 = None

    H128 = make_hadamard_128(dev, torch.float32)
    E, H, I = spec.num_experts, spec.hidden_size, spec.intermediate_size
    fc1_n = (2 * I) if spec.gated else I
    ws_eval = LexiconV4Workspace(H, I, E, spec.top_k, dev, gated=spec.gated, init_max_tokens=256)
    first_moe, last_moe = spec.moe_layers[0], spec.moe_layers[-1]

    manifest_path = out_dir / "lex4-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema": "lexicon_v4",
        "version": 2 if is_trellis else 1,
        "codec": codec,
        "encoder_recipe": {
            "version": "4.2_trellis_l14" if is_trellis else "4.1_multidomain_e2e",
            "codec": codec,
            "domains": [lbl for lbl, _ in dom_specs],
            "calib_tokens_per_domain": int(calib_tokens),
            "base_damp": float(base_damp),
            "boundary_damp": float(boundary_damp) if boundary_damp is not None else float(base_damp),
            "cold_damp": float(cold_damp),
            "bos_clip_mult": float(bos_clip_mult),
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
        f"base_damp={base_damp} boundary_damp={boundary_damp} cold_damp={cold_damp} bos_clip={bos_clip_mult}x",
        flush=True,
    )
    t_all = time.perf_counter()
    for li, L in enumerate(target_layers):
        fname = f"lex4-layer-{L:05d}.lex4"
        fpath = out_dir / fname
        if fpath.exists() and str(L) in manifest["layers"]:
            print(f"[Stage2] L{L:02d} ({li+1:2d}/{len(target_layers)}): {fname} exists -> skip", flush=True)
            continue

        tL = time.perf_counter()
        l_alloc = alloc["layers"][str(L)]
        tier_fc1 = [int(t) for t in l_alloc["tier_fc1"]]
        tier_fc2 = [int(t) for t in l_alloc["tier_fc2"]]

        gate_w, up_w, down_w = src.load_layer_weights(L, dev)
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

        # Reference eval on stratified heldout tokens for EVERY domain BEFORE dropping FP16 weights!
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
                        g_r = F.linear(xe, gate_w[e].to(dev, non_blocking=True)).float()
                        u_r = F.linear(xe, up_w[e].to(dev, non_blocking=True)).float()
                        if spec.swiglu_limit is not None and spec.swiglu_limit > 0.0:
                            g_r = g_r.clamp(max=spec.swiglu_limit)
                            u_r = u_r.clamp(min=-spec.swiglu_limit, max=spec.swiglu_limit)
                        mid_r = (F.silu(g_r) * u_r).to(torch.bfloat16)
                        ye = F.linear(mid_r, down_w[e].to(dev, non_blocking=True)).float() * wt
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

            wg = gate_w[e].to(dev)
            wu = up_w[e].to(dev)
            wd = down_w[e].to(dev)
            H_in_e, He_mid, H_in_ref, H_mid_ref, d_in, d_mid, _, _ = compute_expert_hessians_multidomain(
                dom_batches, e, wg, wu, wd, H_in_global, H128, s_in, s_mid, spec.swiglu_limit, dev,
                base_damp=layer_base_damp, cold_damp=cold_damp, bos_clip_mult=bos_clip_mult, keep_dom_data=False,
            )
            W_gu = torch.cat([apply_rht128(wg, H128, s_in), apply_rht128(wu, H128, s_in)], dim=0)
            Wd_r = apply_rht128(wd, H128, s_mid)

            if is_trellis:
                L_in = precompute_ldlq_L(H_in_e, blk=128, damp_rel=d_in)
                L_md = precompute_ldlq_L(He_mid, blk=128, damp_rel=d_mid)
                _, p0_1, sc1 = ldlq_quantize_trellis_l14(
                    W_gu, t1, g_f32, L_unit_cached=L_in, refit_H=H_in_ref,
                )
                _, p0_2, sc2 = ldlq_quantize_trellis_l14(
                    Wd_r, t2, g_f32, L_unit_cached=L_md, refit_H=H_mid_ref,
                )
                b1 = serialize_matrix_payload(fc1_n, H, t1, p0_1, None, None, sc1, group_size=0, scale_bytes=2, codec="trellis_l14")
                b2 = serialize_matrix_payload(H, I, t2, p0_2, None, None, sc2, group_size=0, scale_bytes=2, codec="trellis_l14")
            else:
                c1, c2 = codecs[t1], codecs[t2]
                blk1, blk2 = max(4, c1.dim), max(4, c2.dim)
                L_in = precompute_ldlq_L(H_in_e, blk=blk1, damp_rel=d_in)
                L_md = precompute_ldlq_L(He_mid, blk=blk2, damp_rel=d_mid)
                _, _, idx1, sgn1, sc1 = ldlq_quantize_matrix(
                    W_gu, None, c1.encode_decode_full, vec_dim=c1.dim, ldlq_block=blk1, group_size=H,
                    scale_dtype="fp16", L_unit_cached=L_in, refit_H=H_in_ref, return_codes=True,
                )
                _, _, idx2, sgn2, sc2 = ldlq_quantize_matrix(
                    Wd_r, None, c2.encode_decode_full, vec_dim=c2.dim, ldlq_block=blk2, group_size=I,
                    scale_dtype="fp16", L_unit_cached=L_md, refit_H=H_mid_ref, return_codes=True,
                )
                p0_1, p1_1, p2_1 = pack_tier_planes(t1, idx1, sgn1)
                p0_2, p1_2, p2_2 = pack_tier_planes(t2, idx2, sgn2)
                b1 = serialize_matrix_payload(fc1_n, H, t1, p0_1, p1_1, p2_1, sc1, group_size=0, scale_bytes=2, codec="symvq")
                b2 = serialize_matrix_payload(H, I, t2, p0_2, p1_2, p2_2, sc2, group_size=0, scale_bytes=2, codec="symvq")
            expert_blobs.append((t1, t2, b1 + b2))

        del gate_w, up_w, down_w, dom_batches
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
