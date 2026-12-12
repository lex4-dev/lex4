"""Physics-driven hardware planner and <5 ms performance estimator for Lex4.

Replaces ad-hoc startup autotuning and dozens of hardcoded per-GPU environment
variables with a single analytical roofline + SM-occupancy + SMEM-capacity model.

Key properties:
  - **100% Python stdlib** (lazy-imports ``torch`` only during live CUDA detection)
    so ``lex4 estimate`` runs in <5 ms on any laptop or server before downloading
    model weights or installing PyTorch.
  - **Zero-env-var optimal defaults:** Given any GPU's physical specs (SM count,
    SMEM per block, L2 cache, compute capability, sustained DRAM bandwidth, and
    FP8/BF16 Tensor Core throughput), derives:
      * Trellis-L14 v3 decode split-K policy ``(sk1, sk2)`` from SM wave saturation
      * Dense linear dispatch boundaries (W8A16 GEMV vs INT8 TC vs FP8 Tensor Core)
      * Cooperative SMEM ``v45`` prefill threshold and Blackwell ``red.relaxed`` PTX
      * Sparse QSA FP8 attention tiling from SMEM capacity (e.g. 101 KB vs 228 KB)
      * Optimal DFlash2 speculative batch-size schedule from active-expert DRAM cost
  - **Explicit env-var overrides always win:** Every ``LEX4_*`` / ``LEXICON_*``
    override continues to work identically; set ``LEX4_AUTO_PLAN=0`` to disable
    automatic physics planning completely.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

def _env_get(primary: str, legacy: str | None = None, default: str = "") -> str:
    val = os.environ.get(primary)
    if val is not None:
        return val
    if legacy is not None:
        val = os.environ.get(legacy)
        if val is not None:
            return val
    return default


def _env_opt(primary: str, legacy: str | None = None) -> str | None:
    val = os.environ.get(primary)
    if val is not None:
        return val
    if legacy is not None:
        return os.environ.get(legacy)
    return None


GIB = 1024 ** 3
GB = 1e9


# ---------------------------------------------------------------------------
# 1. Hardware Specification (GpuSpec) & Built-in GPU Catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuSpec:
    """Physical hardware characteristics used by the analytical planner."""

    key: str
    name: str
    cc_major: int
    cc_minor: int
    sm_count: int
    smem_per_sm_kb: int
    l2_cache_mb: float
    mem_total_gb: float
    usable_mem_gb: float
    mem_bw_gbps: float
    fp8_tflops: float
    bf16_tflops: float
    unified_memory: bool = False

    @property
    def cc(self) -> tuple[int, int]:
        return (self.cc_major, self.cc_minor)

    @property
    def arch_tag(self) -> str:
        return f"sm_{self.cc_major}{self.cc_minor}"

    @property
    def is_blackwell(self) -> bool:
        return self.cc_major >= 10

    @property
    def is_sm120_family(self) -> bool:
        return self.cc_major == 12

    @property
    def has_fp8_tc(self) -> bool:
        return self.cc >= (8, 9)

    @property
    def has_red_f32(self) -> bool:
        return self.cc_major >= 9

    @property
    def has_red_bf16(self) -> bool:
        return self.cc_major >= 9

    @property
    def fp8_ridge_ops_per_byte(self) -> float:
        """Compute-to-bandwidth ridge point (FP8 ops / DRAM byte)."""
        return (self.fp8_tflops * 1e12) / max(self.mem_bw_gbps * 1e9, 1.0)

    @property
    def bf16_ridge_ops_per_byte(self) -> float:
        """Compute-to-bandwidth ridge point (BF16 ops / DRAM byte)."""
        return (self.bf16_tflops * 1e12) / max(self.mem_bw_gbps * 1e9, 1.0)


# Sustained empirical/spec hardware table for common local & datacenter GPUs.
GPU_CATALOG: dict[str, GpuSpec] = {
    "gb10": GpuSpec(
        key="gb10",
        name="NVIDIA DGX Spark (GB10, 128 GB)",
        cc_major=12,
        cc_minor=1,
        sm_count=48,
        smem_per_sm_kb=101,
        l2_cache_mb=24.0,
        mem_total_gb=128.0,
        usable_mem_gb=121.6,
        mem_bw_gbps=265.0,
        fp8_tflops=200.0,
        bf16_tflops=100.0,
        unified_memory=True,
    ),
    "rtx5090": GpuSpec(
        key="rtx5090",
        name="NVIDIA GeForce RTX 5090 (32 GB)",
        cc_major=12,
        cc_minor=0,
        sm_count=170,
        smem_per_sm_kb=101,
        l2_cache_mb=96.0,
        mem_total_gb=32.0,
        usable_mem_gb=31.2,
        mem_bw_gbps=1792.0,
        fp8_tflops=838.0,
        bf16_tflops=419.0,
        unified_memory=False,
    ),
    "rtx6000-blackwell": GpuSpec(
        key="rtx6000-blackwell",
        name="NVIDIA RTX PRO 6000 Blackwell (96 GB)",
        cc_major=12,
        cc_minor=0,
        sm_count=188,
        smem_per_sm_kb=101,
        l2_cache_mb=128.0,
        mem_total_gb=96.0,
        usable_mem_gb=94.5,
        mem_bw_gbps=1792.0,
        fp8_tflops=1000.0,
        bf16_tflops=500.0,
        unified_memory=False,
    ),
    "rtx4090": GpuSpec(
        key="rtx4090",
        name="NVIDIA GeForce RTX 4090 (24 GB)",
        cc_major=8,
        cc_minor=9,
        sm_count=128,
        smem_per_sm_kb=101,
        l2_cache_mb=72.0,
        mem_total_gb=24.0,
        usable_mem_gb=23.2,
        mem_bw_gbps=1008.0,
        fp8_tflops=330.0,
        bf16_tflops=165.0,
        unified_memory=False,
    ),
    "a100": GpuSpec(
        key="a100",
        name="NVIDIA A100 80GB SXM4",
        cc_major=8,
        cc_minor=0,
        sm_count=108,
        smem_per_sm_kb=164,
        l2_cache_mb=40.0,
        mem_total_gb=80.0,
        usable_mem_gb=78.5,
        mem_bw_gbps=2039.0,
        fp8_tflops=312.0,
        bf16_tflops=312.0,
        unified_memory=False,
    ),
    "rtx3090": GpuSpec(
        key="rtx3090",
        name="NVIDIA GeForce RTX 3090 (24 GB)",
        cc_major=8,
        cc_minor=6,
        sm_count=82,
        smem_per_sm_kb=101,
        l2_cache_mb=6.0,
        mem_total_gb=24.0,
        usable_mem_gb=23.2,
        mem_bw_gbps=936.0,
        fp8_tflops=71.0,
        bf16_tflops=71.0,
        unified_memory=False,
    ),
    "h100": GpuSpec(
        key="h100",
        name="NVIDIA H100 80GB HBM3",
        cc_major=9,
        cc_minor=0,
        sm_count=132,
        smem_per_sm_kb=228,
        l2_cache_mb=50.0,
        mem_total_gb=80.0,
        usable_mem_gb=78.5,
        mem_bw_gbps=3350.0,
        fp8_tflops=1979.0,
        bf16_tflops=989.0,
        unified_memory=False,
    ),
    "h200": GpuSpec(
        key="h200",
        name="NVIDIA H200 141GB HBM3e",
        cc_major=9,
        cc_minor=0,
        sm_count=132,
        smem_per_sm_kb=228,
        l2_cache_mb=50.0,
        mem_total_gb=141.0,
        usable_mem_gb=139.0,
        mem_bw_gbps=4800.0,
        fp8_tflops=1979.0,
        bf16_tflops=989.0,
        unified_memory=False,
    ),
    "b200": GpuSpec(
        key="b200",
        name="NVIDIA B200 192GB HBM3e",
        cc_major=10,
        cc_minor=0,
        sm_count=148,
        smem_per_sm_kb=228,
        l2_cache_mb=126.0,
        mem_total_gb=192.0,
        usable_mem_gb=189.0,
        mem_bw_gbps=8000.0,
        fp8_tflops=4500.0,
        bf16_tflops=2250.0,
        unified_memory=False,
    ),
}

GPU_ALIASES: dict[str, str] = {
    "gb10": "gb10",
    "spark": "gb10",
    "dgx-spark": "gb10",
    "sm121": "gb10",
    "sm121a": "gb10",
    "5090": "rtx5090",
    "rtx5090": "rtx5090",
    "rtx-5090": "rtx5090",
    "rtx6000": "rtx6000-blackwell",
    "rtx-pro-6000": "rtx6000-blackwell",
    "rtx6000-blackwell": "rtx6000-blackwell",
    "pro6000": "rtx6000-blackwell",
    "4090": "rtx4090",
    "rtx4090": "rtx4090",
    "rtx-4090": "rtx4090",
    "a100": "a100",
    "a100-80gb": "a100",
    "3090": "rtx3090",
    "rtx3090": "rtx3090",
    "rtx-3090": "rtx3090",
    "h100": "h100",
    "h200": "h200",
    "b200": "b200",
}


def resolve_gpu_spec(name: str) -> GpuSpec:
    """Look up a GPU preset by canonical key or common alias."""
    raw = name.strip().lower().replace("_", "-")
    key = GPU_ALIASES.get(raw)
    if key is None:
        for alias, target in GPU_ALIASES.items():
            if alias in raw:
                key = target
                break
    if key is None:
        valid = ", ".join(GPU_CATALOG.keys())
        raise ValueError(f"Unknown GPU preset {name!r}. Choose one of: {valid}, auto")
    return GPU_CATALOG[key]


def _match_catalog_by_name_and_cc(name: str, cc_major: int, cc_minor: int, mem_gb: float) -> GpuSpec | None:
    lo = name.lower()
    if "gb10" in lo or (cc_major == 12 and cc_minor == 1):
        return GPU_CATALOG["gb10"]
    if "pro 6000" in lo or ("6000" in lo and cc_major == 12):
        return GPU_CATALOG["rtx6000-blackwell"]
    if "5090" in lo:
        return GPU_CATALOG["rtx5090"]
    if "4090" in lo:
        return GPU_CATALOG["rtx4090"]
    if "b200" in lo or "b100" in lo or cc_major == 10:
        return GPU_CATALOG["b200"]
    if "h200" in lo or (cc_major == 9 and mem_gb >= 120.0):
        return GPU_CATALOG["h200"]
    if "h100" in lo or cc_major == 9:
        return GPU_CATALOG["h100"]
    return None


def _synthesize_gpu_spec(
    name: str,
    cc_major: int,
    cc_minor: int,
    sm_count: int,
    smem_per_sm_kb: int,
    l2_cache_mb: float,
    mem_total_gb: float,
) -> GpuSpec:
    """Synthesize a calibrated GpuSpec for any unrecognized NVIDIA GPU from device properties."""
    matched = _match_catalog_by_name_and_cc(name, cc_major, cc_minor, mem_total_gb)
    if matched is not None:
        usable = round(mem_total_gb * (0.95 if matched.unified_memory else 0.98), 1)
        return GpuSpec(
            key=matched.key,
            name=name or matched.name,
            cc_major=cc_major,
            cc_minor=cc_minor,
            sm_count=sm_count or matched.sm_count,
            smem_per_sm_kb=smem_per_sm_kb or matched.smem_per_sm_kb,
            l2_cache_mb=l2_cache_mb or matched.l2_cache_mb,
            mem_total_gb=round(mem_total_gb, 1) if mem_total_gb > 0 else matched.mem_total_gb,
            usable_mem_gb=usable if mem_total_gb > 0 else matched.usable_mem_gb,
            mem_bw_gbps=matched.mem_bw_gbps,
            fp8_tflops=matched.fp8_tflops,
            bf16_tflops=matched.bf16_tflops,
            unified_memory=matched.unified_memory,
        )

    # First-principles fallback estimate scaled by SM count and architecture generation.
    sm = max(sm_count, 16)
    if cc_major >= 12:
        tflops_per_sm_fp8 = 4.5
        bw_per_sm = 9.5
    elif cc_major >= 10:
        tflops_per_sm_fp8 = 30.0
        bw_per_sm = 54.0
    elif cc_major == 9:
        tflops_per_sm_fp8 = 15.0
        bw_per_sm = 25.0
    elif (cc_major, cc_minor) >= (8, 9):
        tflops_per_sm_fp8 = 2.6
        bw_per_sm = 7.8
    else:
        tflops_per_sm_fp8 = 1.4
        bw_per_sm = 7.5
    fp8_tf = round(sm * tflops_per_sm_fp8, 1)
    return GpuSpec(
        key=f"sm{cc_major}{cc_minor}-{sm}sm",
        name=name or f"NVIDIA GPU (sm_{cc_major}{cc_minor})",
        cc_major=cc_major,
        cc_minor=cc_minor,
        sm_count=sm,
        smem_per_sm_kb=max(smem_per_sm_kb, 48),
        l2_cache_mb=max(l2_cache_mb, 8.0),
        mem_total_gb=round(max(mem_total_gb, 8.0), 1),
        usable_mem_gb=round(max(mem_total_gb * 0.96, 7.5), 1),
        mem_bw_gbps=round(sm * bw_per_sm, 1),
        fp8_tflops=fp8_tf,
        bf16_tflops=round(fp8_tf * 0.5, 1),
        unified_memory=False,
    )


_DETECTED_GPU_CACHE: dict[int, GpuSpec] = {}


def detect_gpu_spec(device_index: int = 0, *, fallback: str = "gb10") -> GpuSpec:
    """Detect the active CUDA GPU (<1 ms) via PyTorch or nvidia-smi, falling back cleanly."""
    if device_index in _DETECTED_GPU_CACHE:
        return _DETECTED_GPU_CACHE[device_index]

    # 1) Fast path: live torch.cuda device properties (when running inside engine/vLLM).
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device_index)
            smem_optin = getattr(props, "shared_memory_per_block_optin", None) or getattr(
                props, "max_shared_memory_per_block", 101 * 1024
            )
            l2_bytes = getattr(props, "L2_cache_size", 0) or getattr(props, "l2_cache_size", 0) or 0
            spec = _synthesize_gpu_spec(
                name=str(props.name),
                cc_major=int(props.major),
                cc_minor=int(props.minor),
                sm_count=int(props.multi_processor_count),
                smem_per_sm_kb=int(round(smem_optin / 1024.0)),
                l2_cache_mb=round(l2_bytes / (1024.0 * 1024.0), 1) if l2_bytes > 0 else 0.0,
                mem_total_gb=float(props.total_memory) / GIB,
            )
            _DETECTED_GPU_CACHE[device_index] = spec
            return spec
    except Exception:
        pass

    # 2) Zero-torch host path: nvidia-smi query (works on bare host CLI).
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = subprocess.run(
                [smi, "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
                check=False,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=3.0,
            )
            lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            if res.returncode == 0 and device_index < len(lines):
                parts = [p.strip() for p in lines[device_index].split(",")]
                if len(parts) >= 2:
                    gname = parts[0]
                    cc_parts = parts[1].split(".")
                    cc_maj = int(cc_parts[0])
                    cc_min = int(cc_parts[1]) if len(cc_parts) > 1 else 0
                    mem_gb = 0.0
                    if len(parts) >= 3:
                        try:
                            mem_gb = float(parts[2]) / 1024.0
                        except ValueError:
                            mem_gb = 0.0
                    matched = _match_catalog_by_name_and_cc(gname, cc_maj, cc_min, mem_gb)
                    if matched is not None:
                        _DETECTED_GPU_CACHE[device_index] = matched
                        return matched
                    spec = _synthesize_gpu_spec(gname, cc_maj, cc_min, 0, 0, 0.0, mem_gb)
                    _DETECTED_GPU_CACHE[device_index] = spec
                    return spec
        except Exception:
            pass

    return resolve_gpu_spec(fallback)


# ---------------------------------------------------------------------------
# 2. Analytical Execution Plan (Zero-Env-Var Kernel & Serving Policy)
# ---------------------------------------------------------------------------


def expected_active_experts(num_tokens: int, num_experts: int, top_k: int) -> float:
    """Expected unique experts activated by ``num_tokens`` routed tokens (coupon-collector)."""
    if num_tokens <= 0 or num_experts <= 0 or top_k <= 0:
        return 0.0
    k = min(top_k, num_experts)
    if k >= num_experts:
        return float(num_experts)
    p_miss = ((num_experts - k) / float(num_experts)) ** num_tokens
    return float(num_experts) * (1.0 - p_miss)


def plan_decode_split_k(
    spec: GpuSpec,
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
) -> tuple[int, int]:
    """Derive optimal Trellis-L14 v3 decode split-K ``(sk1, sk2)`` from SM wave saturation.

    In ``v44_trellis_v3_unique_decode_gemm`` each CTA covers ``BLOCK_N = 128`` output columns
    for one active expert:
      - FC1 has ``2 * I / 128`` N-blocks/expert and uses zero-atomic dual-buffer split-K2
        (beneficial while ``ctas_per_sm < 14.5``).
      - FC2 has ``H / 128`` N-blocks/expert (2x wider on standard MoEs) and reduces via
        atomic ``red.relaxed.f32`` (higher split-K overhead, beneficial while
        ``ctas_per_sm < 11.5``).

    On GB10 (48 SMs, Qwen4 E=256, top_k=8, H=2048, I=512):
      - ``sk1 = 2`` for ``T <= 12``, ``1`` for ``T >= 13``
      - ``sk2 = 2`` for ``T <= 4``,  ``1`` for ``T >= 5``
    On RTX 5090 (170 SMs) / H100 (132 SMs), split-K automatically stays enabled to larger T
    so all SMs remain saturated.
    """
    sm = max(spec.sm_count, 1)
    e_act = expected_active_experts(num_tokens, num_experts, top_k)
    n_tiles_fc1 = max(1, (2 * intermediate_size + 127) // 128)
    n_tiles_fc2 = max(1, (hidden_size + 127) // 128)

    ctas_per_sm_fc1 = (e_act * n_tiles_fc1) / sm
    ctas_per_sm_fc2 = (e_act * n_tiles_fc2) / sm

    can_sk1 = (hidden_size >> 7) >= 2
    can_sk2 = (intermediate_size >> 7) >= 2
    sk1 = 2 if (can_sk1 and ctas_per_sm_fc1 < 14.0) else 1
    sk2 = 2 if (can_sk2 and ctas_per_sm_fc2 < 11.5) else 1
    return sk1, sk2


def plan_qsa_fp8_prefill_tile(spec: GpuSpec) -> tuple[int, int, int, int, bool, bool]:
    """Derive ``(bn, splits, nw, stages, fused_slots, pdl)`` for FP8 QSA prefill from SMEM.

    - ``smem_per_sm_kb <= 128`` (GB10, RTX 5090, RTX 4090 @ 101 KB):
      ``(bn=16, splits=1, nw=2, stages=3, fused_slots=True, pdl=False)`` — avoids SMEM
      occupancy cliffs and eliminates 1.34 GB/chunk slot-table traffic (-39 ms/8K chunk on GB10).
    - ``smem_per_sm_kb >= 192`` (H100 / H200 / B200 / GB300 @ 228 KB):
      ``(bn=64, splits=1, nw=4, stages=5, fused_slots=False, pdl=True)`` — native datacenter tile.
    """
    if spec.smem_per_sm_kb <= 128:
        return (16, 1, 2, 3, True, False)
    return (64, 1, 4, 5, False, True)


@dataclass(frozen=True)
class ExecutionPlan:
    """Complete physics-derived runtime plan for a target GPU."""

    gpu: GpuSpec
    paged: bool
    # MoE prefill
    prefill_chunk: int
    v3_prefill_fp8: bool
    v3_prefill_v45: bool
    v3_prefill_red_bf16: bool
    v3_v45_min_t: int
    # Dense linear 8-bit dispatch
    w8a16_dense: bool
    w8a16_hc: bool
    w8a16_shared_expert: bool
    w8a16_lmhead: bool
    w8a16_draft: bool
    fp8_prefill_dense: bool
    fp8_draft: bool
    fp8_lmhead: bool
    prefill_dense_fp8: bool
    prefill_hc_fp8: bool
    prefill_hc_bf16: bool
    gemv_max_m: int
    int8_mm_max_m: int
    fp8_gemv_max_m: int
    fp8_pad64: bool
    # Qwen4 / SM12x fast ops
    sm121_hc_fused: bool
    sm121_hc_i8: bool
    sm121_hc_cutedsl: bool
    sm121_qsa_tuned: bool
    sm121_qsa_fp8: bool
    qsa_fp8_prefill_tile: tuple[int, int, int, int, bool, bool]
    # Speculative decoding helpers
    dflash_hot_vocab: int
    adapt_gear: bool
    adapt_window: int
    adapt_down_ratio: float
    adapt_down_instant: float
    adapt_confirm_down: int
    adapt_up_ratio: float
    adapt_up_instant: float
    adapt_confirm_up: int

    def to_env_defaults(self) -> dict[str, str]:
        """Translate this plan into ``LEX4_*`` default environment variables."""
        env: dict[str, str] = {
            "LEX4_PREFILL_CHUNK": str(self.prefill_chunk),
            "LEX4_V3_PREFILL_FP8": "1" if self.v3_prefill_fp8 else "0",
            "LEX4_V3_PREFILL_V45": "1" if self.v3_prefill_v45 else "0",
            "LEX4_V3_PREFILL_RED_BF16": "1" if self.v3_prefill_red_bf16 else "0",
            "LEX4_V3_V45_MIN_T": str(self.v3_v45_min_t),
            "LEX4_W8A16_DENSE": "1" if self.w8a16_dense else "0",
            "LEX4_W8A16_HC": "1" if self.w8a16_hc else "0",
            "LEX4_W8A16_SHARED_EXPERT": "1" if self.w8a16_shared_expert else "0",
            "LEX4_W8A16_LMHEAD": "1" if self.w8a16_lmhead else "0",
            "LEX4_W8A16_DRAFT": "1" if self.w8a16_draft else "0",
            "LEX4_FP8_PREFILL_DENSE": "1" if self.fp8_prefill_dense else "0",
            "LEX4_FP8_DRAFT": "1" if self.fp8_draft else "0",
            "LEX4_FP8_LMHEAD": "1" if self.fp8_lmhead else "0",
            "LEX4_PREFILL_DENSE_FP8": "1" if self.prefill_dense_fp8 else "0",
            "LEX4_PREFILL_HC_FP8": "1" if self.prefill_hc_fp8 else "0",
            "LEX4_PREFILL_HC_BF16": "1" if self.prefill_hc_bf16 else "0",
            "LEX4_W8A16_GEMV_MAX_M": str(self.gemv_max_m),
            "LEX4_INT8_MM_MAX_M": str(self.int8_mm_max_m),
            "LEX4_FP8_GEMV_MAX_M": str(self.fp8_gemv_max_m),
            "LEX4_FP8_PAD64": "1" if self.fp8_pad64 else "0",
            "LEX4_SM121_HC_FUSED": "1" if self.sm121_hc_fused else "0",
            "LEX4_SM121_HC_I8": "1" if self.sm121_hc_i8 else "0",
            "LEX4_SM121_HC_CUTEDSL": "1" if self.sm121_hc_cutedsl else "0",
            "LEX4_SM121_QSA_TUNED": "1" if self.sm121_qsa_tuned else "0",
            "LEX4_SM121_QSA_FP8": "1" if self.sm121_qsa_fp8 else "0",
            "LEX4_DFLASH_HOT_VOCAB": str(self.dflash_hot_vocab),
        }
        if self.adapt_gear:
            env.update(
                {
                    "LEX4_ADAPT_GEAR": "1",
                    "LEX4_ADAPT_WINDOW": str(self.adapt_window),
                    "LEX4_ADAPT_DOWN_RATIO": f"{self.adapt_down_ratio:.2f}",
                    "LEX4_ADAPT_DOWN_INSTANT": f"{self.adapt_down_instant:.2f}",
                    "LEX4_ADAPT_CONFIRM_DOWN": str(self.adapt_confirm_down),
                    "LEX4_ADAPT_UP_RATIO": f"{self.adapt_up_ratio:.2f}",
                    "LEX4_ADAPT_UP_INSTANT": f"{self.adapt_up_instant:.2f}",
                    "LEX4_ADAPT_CONFIRM_UP": str(self.adapt_confirm_up),
                }
            )
        return env

    def summary_line(self) -> str:
        bn, sp, nw, st, fused, _ = self.qsa_fp8_prefill_tile
        pf_tag = (
            ("v45_fp8_red_bf16" if self.v3_prefill_red_bf16 else "v45_fp8")
            if self.v3_prefill_v45
            else ("fp8_mma" if self.v3_prefill_fp8 else "bf16_mma")
        )
        return (
            f"({self.gpu.name}, {self.gpu.arch_tag}, {self.gpu.sm_count} SMs, "
            f"{self.gpu.smem_per_sm_kb} KB SMEM, {self.gpu.mem_bw_gbps:.0f} GB/s, "
            f"{self.gpu.fp8_tflops:.0f} TFLOPS FP8): "
            f"chunk={self.prefill_chunk}, prefill={pf_tag}@T>={self.v3_v45_min_t}, "
            f"dense=i8_gemv<={self.gemv_max_m}/i8_mm<={self.int8_mm_max_m}/"
            f"{'fp8_pf' if self.prefill_dense_fp8 else 'bf16_pf'}, "
            f"qsa_fp8=bn{bn}/nw{nw}/st{st}/{'fused' if fused else 'split'}, "
            f"hot_vocab={self.dflash_hot_vocab}"
        )


def derive_execution_plan(spec: GpuSpec, *, paged: bool = False) -> ExecutionPlan:
    """Derive a complete zero-env-var execution plan analytically from ``GpuSpec``."""
    # Portable SM89+ (Ada/Hopper/Blackwell) native mma.m16n8k32.e4m3 cooperative v45 prefill;
    # SM80/SM86 (A100/RTX 3090) cleanly use exact BF16 Tensor Core MMA.
    use_fp8_moe = spec.has_fp8_tc
    use_v45 = use_fp8_moe
    use_red_bf16 = use_v45 and spec.has_red_bf16

    # Cooperative BM=128 weight reuse in v45 pays off once avg tokens/expert >= ~32
    # (T >= 1024 for E=256, top_k=8), keeping small prefills on low-M tiles.
    v45_min_t = 1024

    # Cold-DRAM GEMV vs Tensor Core crossover:
    # - Cooperative W8A16 GEMV reads 1 byte/weight with 1 launch and stays bandwidth-bound
    #   up to M=8 on all Blackwell/Hopper/Ada GPUs (M=8 matches the 8-wide register tile).
    # - INT8 Tensor Core (_int_mm, m_pad>=24) bridges M=9..64 on SM12x (where cuBLASLt FP8
    #   needs m_pad=64 to hit its fast tile) and M=9..32 on H100/B200 (where native FP8 TC
    #   saturates earlier).
    gemv_max_m = 8
    int8_mm_max_m = 64 if spec.is_sm120_family else (32 if spec.has_fp8_tc else 64)
    fp8_pad64 = spec.is_sm120_family

    qsa_tile = plan_qsa_fp8_prefill_tile(spec)

    # Paged 320B models bound prefill chunk to 512 (~45 MiB scratch) and keep GLM adapt defaults;
    # 100% RAM-resident models use full 8192 chunks + Qwen4/Blackwell hysteresis.
    prefill_chunk = 512 if paged else 8192
    enable_w8_dense = not paged
    hot_vocab = 0 if paged else 49152

    return ExecutionPlan(
        gpu=spec,
        paged=paged,
        prefill_chunk=prefill_chunk,
        v3_prefill_fp8=use_fp8_moe,
        v3_prefill_v45=use_v45,
        v3_prefill_red_bf16=use_red_bf16,
        v3_v45_min_t=v45_min_t,
        w8a16_dense=enable_w8_dense,
        w8a16_hc=enable_w8_dense,
        w8a16_shared_expert=enable_w8_dense,
        w8a16_lmhead=enable_w8_dense,
        w8a16_draft=enable_w8_dense,
        fp8_prefill_dense=False,
        fp8_draft=False,
        fp8_lmhead=False,
        prefill_dense_fp8=enable_w8_dense and spec.has_fp8_tc,
        prefill_hc_fp8=False,
        prefill_hc_bf16=enable_w8_dense,
        gemv_max_m=gemv_max_m,
        int8_mm_max_m=int8_mm_max_m,
        fp8_gemv_max_m=gemv_max_m,
        fp8_pad64=fp8_pad64,
        sm121_hc_fused=spec.is_sm120_family,
        sm121_hc_i8=spec.is_sm120_family,
        sm121_hc_cutedsl=spec.is_sm120_family,
        sm121_qsa_tuned=spec.is_sm120_family,
        sm121_qsa_fp8=spec.is_sm120_family,
        qsa_fp8_prefill_tile=qsa_tile,
        dflash_hot_vocab=hot_vocab,
        adapt_gear=not paged,
        adapt_window=12,
        adapt_down_ratio=0.14,
        adapt_down_instant=0.10,
        adapt_confirm_down=2,
        adapt_up_ratio=0.72,
        adapt_up_instant=0.78,
        adapt_confirm_up=2,
    )


_ACTIVE_PLAN: ExecutionPlan | None = None


def get_active_plan(*, refresh: bool = False) -> ExecutionPlan:
    """Return the cached physics ExecutionPlan for the active GPU."""
    global _ACTIVE_PLAN
    if _ACTIVE_PLAN is None or refresh:
        gpu_override = _env_opt("LEX4_GPU_PRESET", "LEXICON_GPU_PRESET")
        spec = resolve_gpu_spec(gpu_override) if gpu_override else detect_gpu_spec()
        budget = float(_env_get("LEX4_CACHE_BUDGET_GB", "LEXICON_V4_CACHE_BUDGET_GB", "0") or "0")
        _ACTIVE_PLAN = derive_execution_plan(spec, paged=(budget > 0.0))
    return _ACTIVE_PLAN


def apply_auto_plan_to_env(
    environ: dict[str, str] | None = None,
    *,
    spec: GpuSpec | None = None,
    paged: bool | None = None,
) -> ExecutionPlan | None:
    """Populate physics-derived ``LEX4_*`` defaults for any unset env var (opt-out: ``LEX4_AUTO_PLAN=0``).

    Explicit user settings (either ``LEX4_*`` or legacy ``LEXICON_*``) are never overwritten.
    """
    env = os.environ if environ is None else environ
    if env.get("LEX4_AUTO_PLAN", env.get("LEXICON_AUTO_PLAN", "1")) == "0":
        return None

    if spec is None:
        gpu_override = env.get("LEX4_GPU_PRESET") or env.get("LEXICON_GPU_PRESET")
        spec = resolve_gpu_spec(gpu_override) if gpu_override else detect_gpu_spec()
    if paged is None:
        budget = float(env.get("LEX4_CACHE_BUDGET_GB") or env.get("LEXICON_V4_CACHE_BUDGET_GB") or "0")
        paged = budget > 0.0

    plan = derive_execution_plan(spec, paged=paged)
    global _ACTIVE_PLAN
    if environ is None:
        _ACTIVE_PLAN = plan

    # Respect both LEX4_* and legacy LEXICON_* / LEXICON_V4_* user overrides.
    for key, val in plan.to_env_defaults().items():
        legacy = key.replace("LEX4_", "LEXICON_", 1)
        legacy_v4 = key.replace("LEX4_", "LEXICON_V4_", 1)
        if key not in env and legacy not in env and legacy_v4 not in env:
            env[key] = val
    return plan


# ---------------------------------------------------------------------------
# 3. Model Specification & <5 ms Analytical Performance Estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Architecture geometry needed for <5 ms memory & roofline tok/s estimation."""

    key: str
    name: str
    num_layers: int
    num_moe_layers: int
    num_experts: int
    top_k: int
    hidden_size: int
    moe_intermediate_size: int
    vocab_size: int
    bpw: float
    moe_bytes_gb: float
    non_moe_disk_gb: float
    dense_active_bytes_gb: float  # dense/HC/attention/LM-head bytes read per decode step (W8A16)
    kv_kb_per_token_fp8: float  # effective page-aligned FP8 KV + indexer/SSM overhead per token
    has_ple_gb: float = 0.0
    max_context_default: int = 262144
    drafter_gb: float = 0.65
    is_hybrid_gdn_qsa: bool = False
    num_full_attn_layers: int = 0
    prefill_dense_overhead_ms_8k_gb10: float = 480.0
    moe_fp8_eff: float = 0.26  # fraction of peak FP8 TC achieved by v45 decode-on-load MMA
    spec_accept_code: float = 0.78
    spec_accept_prose: float = 0.38
    spec_accept_structured: float = 0.94


MODEL_CATALOG: dict[str, ModelSpec] = {
    "qwen4-35b-a3b": ModelSpec(
        key="qwen4-35b-a3b",
        name="Qwen4-35B-A3B-LEX4-v3 (4.25 bpw)",
        num_layers=40,
        num_moe_layers=40,
        num_experts=256,
        top_k=8,
        hidden_size=2048,
        moe_intermediate_size=512,
        vocab_size=248320,
        bpw=4.25,
        moe_bytes_gb=17.14,
        non_moe_disk_gb=49.22,
        dense_active_bytes_gb=1.82,
        kv_kb_per_token_fp8=18.74,
        has_ple_gb=40.96,
        max_context_default=300000,
        drafter_gb=0.65,
        is_hybrid_gdn_qsa=True,
        num_full_attn_layers=10,
        prefill_dense_overhead_ms_8k_gb10=835.0,
        moe_fp8_eff=0.26,
        spec_accept_code=0.77,
        spec_accept_prose=0.38,
        spec_accept_structured=0.96,
    ),
    "glm-5.3-flash": ModelSpec(
        key="glm-5.3-flash",
        name="GLM-5.3-Flash-LEX4 (3.50 bpw)",
        num_layers=61,
        num_moe_layers=60,
        num_experts=128,
        top_k=8,
        hidden_size=4096,
        moe_intermediate_size=1536,
        vocab_size=151552,
        bpw=3.50,
        moe_bytes_gb=127.0,
        non_moe_disk_gb=19.5,
        dense_active_bytes_gb=3.40,
        kv_kb_per_token_fp8=24.2,
        has_ple_gb=0.0,
        max_context_default=262144,
        drafter_gb=1.40,
        is_hybrid_gdn_qsa=True,
        num_full_attn_layers=15,
        prefill_dense_overhead_ms_8k_gb10=1450.0,
        moe_fp8_eff=0.24,
        spec_accept_code=0.74,
        spec_accept_prose=0.45,
        spec_accept_structured=0.92,
    ),
    "qwen3-235b-a22b": ModelSpec(
        key="qwen3-235b-a22b",
        name="Qwen3-235B-A22B-LEX4 (3.50 bpw)",
        num_layers=94,
        num_moe_layers=94,
        num_experts=128,
        top_k=8,
        hidden_size=4096,
        moe_intermediate_size=1536,
        vocab_size=151936,
        bpw=3.50,
        moe_bytes_gb=99.6,
        non_moe_disk_gb=10.5,
        dense_active_bytes_gb=4.20,
        kv_kb_per_token_fp8=96.0,
        has_ple_gb=0.0,
        max_context_default=131072,
        drafter_gb=0.0,
        is_hybrid_gdn_qsa=False,
        num_full_attn_layers=94,
        prefill_dense_overhead_ms_8k_gb10=2100.0,
        moe_fp8_eff=0.25,
        spec_accept_code=0.72,
        spec_accept_prose=0.40,
        spec_accept_structured=0.90,
    ),
    "deepseek-v3": ModelSpec(
        key="deepseek-v3",
        name="DeepSeek-V3-671B-LEX4 (3.50 bpw)",
        num_layers=61,
        num_moe_layers=58,
        num_experts=256,
        top_k=8,
        hidden_size=7168,
        moe_intermediate_size=2048,
        vocab_size=129280,
        bpw=3.50,
        moe_bytes_gb=286.0,
        non_moe_disk_gb=24.0,
        dense_active_bytes_gb=6.50,
        kv_kb_per_token_fp8=36.0,
        has_ple_gb=0.0,
        max_context_default=131072,
        drafter_gb=0.0,
        is_hybrid_gdn_qsa=False,
        num_full_attn_layers=61,
        prefill_dense_overhead_ms_8k_gb10=3200.0,
        moe_fp8_eff=0.25,
        spec_accept_code=0.72,
        spec_accept_prose=0.40,
        spec_accept_structured=0.90,
    ),
    "mixtral-8x22b": ModelSpec(
        key="mixtral-8x22b",
        name="Mixtral-8x22B-LEX4 (4.00 bpw)",
        num_layers=56,
        num_moe_layers=56,
        num_experts=8,
        top_k=2,
        hidden_size=6144,
        moe_intermediate_size=16384,
        vocab_size=32768,
        bpw=4.00,
        moe_bytes_gb=68.0,
        non_moe_disk_gb=6.5,
        dense_active_bytes_gb=3.20,
        kv_kb_per_token_fp8=112.0,
        has_ple_gb=0.0,
        max_context_default=65536,
        drafter_gb=0.0,
        is_hybrid_gdn_qsa=False,
        num_full_attn_layers=56,
        prefill_dense_overhead_ms_8k_gb10=1650.0,
        moe_fp8_eff=0.26,
        spec_accept_code=0.70,
        spec_accept_prose=0.40,
        spec_accept_structured=0.88,
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "qwen4": "qwen4-35b-a3b",
    "qwen4-35b": "qwen4-35b-a3b",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "qwen4-35b-a3b-lex4-v3-4.25bpw": "qwen4-35b-a3b",
    "lex4-dev/qwen4-35b-a3b-lex4-v3-4.25bpw": "qwen4-35b-a3b",
    "glm": "glm-5.3-flash",
    "glm-5.3-flash": "glm-5.3-flash",
    "glm-5.3-flash-lex4-3.5bpw": "glm-5.3-flash",
    "lex4-dev/glm-5.3-flash-lex4-3.5bpw": "glm-5.3-flash",
    "qwen3-235b": "qwen3-235b-a22b",
    "qwen3-235b-a22b": "qwen3-235b-a22b",
    "deepseek-v3": "deepseek-v3",
    "deepseek": "deepseek-v3",
    "mixtral": "mixtral-8x22b",
    "mixtral-8x22b": "mixtral-8x22b",
}


def load_model_spec_from_path(path: Path, *, bpw_override: float | None = None) -> ModelSpec:
    """Build a ModelSpec directly from a local model dir (manifest/config) or ``config.json``."""
    p = path.expanduser()
    manifest: dict[str, Any] | None = None
    cfg: dict[str, Any] | None = None

    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if "layers" in data and "codec" in data:
            manifest = data
            cfg_p = p.parent / "config.json"
            if cfg_p.is_file():
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        else:
            cfg = data
            man_p = p.parent / "lex4-manifest.json"
            if man_p.is_file():
                manifest = json.loads(man_p.read_text(encoding="utf-8"))
    elif p.is_dir():
        man_p = p / "lex4-manifest.json"
        cfg_p = p / "config.json"
        if man_p.is_file():
            manifest = json.loads(man_p.read_text(encoding="utf-8"))
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Model path does not exist: {p}")

    if manifest is None and cfg is None:
        raise ValueError(f"No lex4-manifest.json or config.json found at {p}")

    # Support multimodal configs with nested text_config (e.g. Qwen4) and lex4-manifest.json geometry
    tcfg = (cfg or {}).get("text_config") if isinstance((cfg or {}).get("text_config"), dict) else (cfg or {})
    mgeom = (manifest or {}).get("geometry") if isinstance((manifest or {}).get("geometry"), dict) else {}

    num_layers = int(tcfg.get("num_hidden_layers") or (len(manifest["layers"]) if manifest else 40))
    num_moe = int(len(manifest["layers"]) if manifest else tcfg.get("num_moe_layers", num_layers))
    E = int(
        mgeom.get("num_experts")
        or (manifest.get("num_experts") if manifest else None)
        or tcfg.get("num_experts")
        or tcfg.get("n_routed_experts")
        or tcfg.get("num_local_experts")
        or 256
    )
    top_k = int(
        mgeom.get("top_k")
        or (manifest.get("top_k") if manifest else None)
        or tcfg.get("num_experts_per_tok")
        or tcfg.get("top_k")
        or 8
    )
    H = int(
        mgeom.get("hidden_size")
        or (manifest.get("hidden_size") if manifest else None)
        or tcfg.get("hidden_size")
        or 2048
    )
    I = int(
        mgeom.get("intermediate_size")
        or (manifest.get("intermediate_size") if manifest else None)
        or tcfg.get("moe_intermediate_size")
        or tcfg.get("intermediate_size")
        or 512
    )
    vocab = int(tcfg.get("vocab_size") or 151936)
    bpw = float(
        bpw_override
        if bpw_override is not None
        else (
            (
                manifest.get("real_eff_bpw")
                or manifest.get("target_eff_bpw")
                or manifest.get("mean_bpw")
                or manifest.get("target_bpw")
                or 4.0
            )
            if manifest
            else 4.0
        )
    )

    base_dir = p.parent if p.is_file() else p
    lex4_disk_bytes = sum(f.stat().st_size for f in base_dir.glob("lex4-layer-*.lex4")) if bpw_override is None else 0
    if lex4_disk_bytes > 0:
        moe_gb = float(lex4_disk_bytes) / GB
    elif manifest and manifest.get("total_bytes") and bpw_override is None:
        moe_gb = float(manifest["total_bytes"]) / GB
    else:
        # 3 matrices (gate, up, down) per expert + ~0.5% header/scale overhead
        moe_gb = num_moe * E * 3 * H * I * (bpw / 8.0) * 1.005 / GB

    # Non-MoE weights: sum safetensors if present, else estimate analytically
    non_moe_gb = 0.0
    ple_gb = 0.0
    idx_p = base_dir / "model.safetensors.index.json"
    if idx_p.is_file():
        idx = json.loads(idx_p.read_text(encoding="utf-8"))
        tot_st = float((idx.get("metadata") or {}).get("total_size") or 0.0)
        if tot_st > 0:
            non_moe_gb = tot_st / GB
            # Estimate PLE share if present in weight_map
            wmap = idx.get("weight_map") or {}
            if any(".ple." in k or "ngram_embedding" in k for k in wmap):
                ple_gb = round(max(0.0, non_moe_gb - 8.5), 2)
    if non_moe_gb <= 0.0:
        # Rough analytical non-MoE estimate (attention + embeddings + lm_head in BF16)
        attn_params = num_layers * 4 * H * H
        emb_params = 2 * vocab * H
        non_moe_gb = (attn_params + emb_params) * 2.0 / GB

    dense_active_gb = max(0.5, (non_moe_gb - ple_gb) * 0.25)
    n_kv = int(tcfg.get("num_key_value_heads") or max(1, int(tcfg.get("num_attention_heads") or 16) // 4))
    head_dim = int(tcfg.get("head_dim") or (H // max(1, int(tcfg.get("num_attention_heads") or 16))))
    is_hybrid = bool(tcfg.get("layer_types") or "qwen4" in str(tcfg.get("model_type", "")).lower())
    if is_hybrid and isinstance(tcfg.get("layer_types"), list):
        full_attn = sum(1 for lt in tcfg["layer_types"] if "full" in str(lt) or "qsa" in str(lt))
    else:
        full_attn = max(1, num_layers // 4) if is_hybrid else num_layers
    kv_kb_fp8 = max(4.0, (full_attn * 2 * n_kv * head_dim * 1.15) / 1024.0)
    max_ctx = int(tcfg.get("max_position_embeddings") or 262144)

    return ModelSpec(
        key=base_dir.name.lower(),
        name=f"{base_dir.name} ({bpw:.2f} bpw)",
        num_layers=num_layers,
        num_moe_layers=num_moe,
        num_experts=E,
        top_k=top_k,
        hidden_size=H,
        moe_intermediate_size=I,
        vocab_size=vocab,
        bpw=bpw,
        moe_bytes_gb=round(moe_gb, 2),
        non_moe_disk_gb=round(non_moe_gb, 2),
        dense_active_bytes_gb=round(dense_active_gb, 2),
        kv_kb_per_token_fp8=round(kv_kb_fp8, 2),
        has_ple_gb=round(ple_gb, 2),
        max_context_default=min(max_ctx, 300000),
        drafter_gb=0.65 if H <= 2048 else 1.40,
        is_hybrid_gdn_qsa=is_hybrid,
        num_full_attn_layers=full_attn,
        prefill_dense_overhead_ms_8k_gb10=round(num_layers * (H / 2048.0) * 20.8, 1),
    )


def resolve_model_spec(model_ref: str, *, bpw_override: float | None = None) -> ModelSpec:
    """Resolve a model preset key/alias OR a local directory / config.json path."""
    p = Path(model_ref).expanduser()
    if p.exists():
        return load_model_spec_from_path(p, bpw_override=bpw_override)

    raw = model_ref.strip().lower()
    key = MODEL_ALIASES.get(raw)
    if key is None:
        for alias, target in MODEL_ALIASES.items():
            if alias in raw:
                key = target
                break
    if key is None:
        valid = ", ".join(MODEL_CATALOG.keys())
        raise ValueError(f"Unknown model {model_ref!r}. Pass a local path or one of: {valid}")
    base = MODEL_CATALOG[key]
    if bpw_override is None or abs(bpw_override - base.bpw) < 1e-6:
        return base
    scale = float(bpw_override) / max(base.bpw, 0.5)
    return ModelSpec(
        **{
            **asdict(base),
            "bpw": float(bpw_override),
            "name": f"{base.key} ({float(bpw_override):.2f} bpw)",
            "moe_bytes_gb": round(base.moe_bytes_gb * scale, 2),
        }
    )


def _expected_accepted_tokens(d: int, p_accept: float) -> float:
    """Expected target-verified tokens per step for DFlash2 draft depth ``d``."""
    if d <= 0:
        return 1.0
    p = max(0.01, min(0.99, p_accept))
    return 1.0 + p * (1.0 - (p ** d)) / (1.0 - p)


def _estimate_step_ms(
    gpu: GpuSpec,
    model: ModelSpec,
    *,
    batch_size: int,
    draft_depth: int,
    resident_frac: float = 1.0,
) -> float:
    """Roofline decode/verify step latency (ms) for ``T = batch_size * (draft_depth + 1)``."""
    T = max(1, batch_size * (draft_depth + 1))
    e_act = expected_active_experts(T, model.num_experts, model.top_k)
    moe_bytes = (e_act / max(model.num_experts, 1)) * model.moe_bytes_gb

    # Active-expert DRAM time + dense/attention/LM-head W8A16 DRAM time
    # Dense weights are read ONCE across all T tokens in the batch; only activation/KV/SSM
    # traffic scales gently with T.
    moe_dram_ms = (moe_bytes / gpu.mem_bw_gbps) * 1000.0
    dense_bytes = model.dense_active_bytes_gb * (1.0 + 0.005 * max(0, T - 1))
    dense_dram_ms = (dense_bytes / gpu.mem_bw_gbps) * 1000.0

    # Drafter pass (hot-vocab head + compact INT8 body)
    draft_ms = 0.0
    if draft_depth > 0 and model.drafter_gb > 0:
        draft_bytes = model.drafter_gb * (0.40 + 0.025 * batch_size)
        draft_ms = (draft_bytes / gpu.mem_bw_gbps) * 1000.0 + 0.65

    # Compute floor for larger batches (C4/C8)
    flops_t = (
        model.num_moe_layers * T * model.top_k * 6.0 * model.hidden_size * model.moe_intermediate_size
    ) / 1e12
    compute_ms = (flops_t / max(gpu.bf16_tflops * 0.45, 1.0)) * 1000.0

    # FULL CUDA-graph replay + async scheduling overhead (nearly flat across T)
    launch_overhead_ms = 1.65 + 0.03 * T

    # Optional NVMe paging penalty if model exceeds GPU/RAM capacity.
    # In Lex4 `balanced` mode, decode uses async background NVMe prefetch (never stalling
    # synchronously on cold misses) while Zipfian expert locality keeps warm hit rates high;
    # the remaining penalty is modest PCIe/memory contention scaled by the uncached tail.
    paging_ms = 0.0
    if resident_frac < 0.999:
        tail = max(0.0, 1.0 - resident_frac)
        contention_miss = (tail ** 2.2) * 0.012
        miss_bytes_gb = moe_bytes * contention_miss
        paging_ms = (miss_bytes_gb / 5.5) * 1000.0

    return max(moe_dram_ms + dense_dram_ms, compute_ms) + draft_ms + launch_overhead_ms + paging_ms


def recommend_dflash_schedule(
    gpu: GpuSpec,
    model: ModelSpec,
    *,
    max_depth: int = 7,
) -> list[list[int]]:
    """Derive the throughput-optimal DFlash2 ``num_speculative_tokens_per_batch_size`` schedule."""
    best_by_b: dict[int, int] = {}
    for b in (1, 2, 4, 8, 12, 16):
        best_d = 1
        best_tps = -1.0
        for d in range(1, max_depth + 1):
            t_ms = _estimate_step_ms(gpu, model, batch_size=b, draft_depth=d)
            acc = _expected_accepted_tokens(d, model.spec_accept_code)
            tps = (b * acc) / (t_ms / 1000.0)
            if tps > best_tps:
                best_tps = tps
                best_d = d
        best_by_b[b] = best_d

    # Always preserve d=7 at B=1 for high-acceptance code/structured + d=2 at B=9..12 so
    # vLLM captures FULL CUDA graphs for single-stream adapt_gear (low=2 <-> high=7).
    d1 = max_depth
    d2 = min(max(best_by_b[2], 3), max_depth)
    d48 = min(max(min(best_by_b[4], best_by_b[8]), 2), 4)
    if d2 <= d48:
        return [[1, 1, d1], [2, 8, d48], [9, 12, 2], [13, 1024, 1]]
    return [[1, 1, d1], [2, 2, d2], [3, 8, d48], [9, 12, 2], [13, 1024, 1]]


def estimate_performance(
    model: ModelSpec,
    gpu: GpuSpec,
    *,
    context: int | None = None,
    gpu_mem_util: float = 0.85,
    kv_dtype: str = "fp8",
    use_dflash: bool = True,
    vision: bool = False,
) -> dict[str, Any]:
    """Run the <5 ms analytical memory, KV headroom, prefill, decode, and concurrency estimator."""
    t0 = time.perf_counter()
    ctx = int(context or model.max_context_default)
    kv_scale = {"fp8": 1.0, "nvfp4": 0.62, "bf16": 2.0, "fp16": 2.0}.get(kv_dtype.lower(), 1.0)
    kv_kb_tok = model.kv_kb_per_token_fp8 * kv_scale

    # Memory accounting (disk vs live resident GPU/RAM)
    disk_gb = model.moe_bytes_gb + model.non_moe_disk_gb
    # Online W8A16 dense saves ~3.2 GB on unquantized dense projections; vision adds ~1.8 GB
    non_moe_live_gb = max(model.has_ple_gb, model.non_moe_disk_gb - (0.0 if vision else 2.2) - 1.2)
    graph_and_runtime_gb = 1.65 + (model.drafter_gb if use_dflash else 0.0)
    min_non_moe_gb = non_moe_live_gb + graph_and_runtime_gb
    usable_pool_gb = gpu.usable_mem_gb * gpu_mem_util

    # Does the full MoE fit 100% RAM-resident, or does it need Lex4 NVMe O_DIRECT paging?
    if min_non_moe_gb + model.moe_bytes_gb + 2.0 <= usable_pool_gb:
        mode = "100% RAM-resident"
        resident_moe_gb = model.moe_bytes_gb
        resident_frac = 1.0
        kv_budget_gb = max(0.0, usable_pool_gb - (min_non_moe_gb + resident_moe_gb))
    elif min_non_moe_gb + 4.0 < usable_pool_gb:
        # Reserve enough KV for 1.2x requested context (capped at 20% of pool)
        min_kv_gb = min(usable_pool_gb * 0.25, max(2.0, (ctx * 1.2 * kv_kb_tok) / (1024.0 * 1024.0)))
        resident_moe_gb = max(0.0, usable_pool_gb - min_non_moe_gb - min_kv_gb)
        resident_frac = min(1.0, resident_moe_gb / max(model.moe_bytes_gb, 0.1))
        if resident_frac < 0.25:
            mode = "Does not fit (needs larger GPU or TP>=2)"
            resident_moe_gb = 0.0
            resident_frac = 0.0
            kv_budget_gb = 0.0
        else:
            mode = "NVMe O_DIRECT paged"
            kv_budget_gb = min_kv_gb
    else:
        mode = "Does not fit (needs larger GPU or TP>=2)"
        resident_moe_gb = 0.0
        resident_frac = 0.0
        kv_budget_gb = 0.0

    kv_budget_gib = kv_budget_gb * (GB / GIB)
    kv_tokens = int((kv_budget_gib * 1024.0 * 1024.0) / max(kv_kb_tok, 0.1))
    kv_concurrency = kv_tokens / max(ctx, 1)

    plan = derive_execution_plan(gpu, paged=(resident_frac < 0.999))
    schedule = recommend_dflash_schedule(gpu, model) if use_dflash else []

    fits_any = resident_frac > 0.0
    if not fits_any:
        prefill_tok_s = {str(d): 0.0 for d in (8192, 32768, 131072, 262144)}
        no_spec_tok_s = dec_prose = dec_code = dec_struct = 0.0
        concurrency_tok_s = {
            str(b): {"draft_depth": 0, "step_ms": 0.0, "per_stream_tok_s": 0.0, "aggregate_tok_s": 0.0}
            for b in (1, 2, 4, 8)
        }
    else:
        # Prefill roofline across 8K, 32K, 128K, 262K
        # 8K chunk MoE FLOPs = L_moe * 8192 * top_k * 6 * H * I
        moe_flops_8k_t = (
            model.num_moe_layers * 8192 * model.top_k * 6.0 * model.hidden_size * model.moe_intermediate_size
        ) / 1e12
        eff_tflops = (
            gpu.fp8_tflops * model.moe_fp8_eff
            if plan.v3_prefill_fp8
            else gpu.bf16_tflops * (model.moe_fp8_eff * 0.78)
        )
        moe_ms_8k_compute = (moe_flops_8k_t / max(eff_tflops, 1.0)) * 1000.0
        moe_ms_8k_dram = (model.moe_bytes_gb / gpu.mem_bw_gbps) * 1000.0
        moe_ms_8k = max(moe_ms_8k_compute, moe_ms_8k_dram)

        # Scale dense/GDN/QSA overhead from GB10 reference by compute & bandwidth blend
        comp_ratio = 200.0 / max(gpu.fp8_tflops, 1.0)
        bw_ratio = 265.0 / max(gpu.mem_bw_gbps, 1.0)
        dense_ms_8k = model.prefill_dense_overhead_ms_8k_gb10 * (0.55 * comp_ratio + 0.45 * bw_ratio)
        if not gpu.is_sm120_family and gpu.smem_per_sm_kb >= 192:
            dense_ms_8k *= 0.92  # 228 KB SMEM datacenter attention advantage

        base_chunk_ms = moe_ms_8k + dense_ms_8k
        prefill_tok_s = {}
        for depth in (8192, 32768, 131072, 262144):
            n_chunks = depth / 8192.0
            # Small first-chunk setup overhead (~4% at 8K) + gentle O(depth) QSA/indexer scaling
            setup_factor = 1.035 if depth <= 8192 else 1.0
            attn_depth_factor = 1.0 + (
                0.00038 * (depth / 1024.0) if model.is_hybrid_gdn_qsa else 0.0014 * (depth / 1024.0)
            )
            total_s = (base_chunk_ms * n_chunks * setup_factor * attn_depth_factor) / 1000.0
            if resident_frac < 0.999:
                # Paged prefill streams cold experts off NVMe
                cold_gb = model.moe_bytes_gb * (1.0 - resident_frac)
                total_s += (cold_gb / 5.5) * min(n_chunks, 2.0)
            prefill_tok_s[str(depth)] = round(depth / max(total_s, 1e-6), 1)

        # Decode estimates (no-spec + DFlash2 prose/code/structured)
        step_b1_d0 = _estimate_step_ms(gpu, model, batch_size=1, draft_depth=0, resident_frac=resident_frac)
        no_spec_tok_s = round(1000.0 / max(step_b1_d0, 0.1), 1)

        if use_dflash:
            step_prose = _estimate_step_ms(gpu, model, batch_size=1, draft_depth=2, resident_frac=resident_frac)
            step_high = _estimate_step_ms(gpu, model, batch_size=1, draft_depth=7, resident_frac=resident_frac)
            dec_prose = round(_expected_accepted_tokens(2, model.spec_accept_prose) / (step_prose / 1000.0), 1)
            dec_code = round(_expected_accepted_tokens(7, model.spec_accept_code) / (step_high / 1000.0), 1)
            dec_struct = round(_expected_accepted_tokens(7, model.spec_accept_structured) / (step_high / 1000.0), 1)
        else:
            dec_prose = dec_code = dec_struct = no_spec_tok_s

        # Concurrency aggregate estimates (C1, C2, C4, C8 over 256-tok code responses)
        def _d_for_b(b: int) -> int:
            if not use_dflash:
                return 0
            for lo, hi, d in schedule:
                if lo <= b <= hi:
                    return d
            return 1

        concurrency_tok_s = {}
        for b in (1, 2, 4, 8):
            d = _d_for_b(b)
            step_ms = _estimate_step_ms(gpu, model, batch_size=b, draft_depth=d, resident_frac=resident_frac)
            acc = _expected_accepted_tokens(d, model.spec_accept_code) if d > 0 else 1.0
            stream_dec_tps = acc / (step_ms / 1000.0)
            # Include ~155-token prompt TTFT amortization over 256 output tokens
            ttft_s = (0.12 + 0.022 * b) * bw_ratio
            wall_s = ttft_s + 256.0 / max(stream_dec_tps, 0.1)
            agg_tps = (b * 256.0) / wall_s
            concurrency_tok_s[str(b)] = {
                "draft_depth": d,
                "step_ms": round(step_ms, 2),
                "per_stream_tok_s": round(stream_dec_tps, 1),
                "aggregate_tok_s": round(agg_tps, 1),
            }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    sk1_t8, sk2_t8 = plan_decode_split_k(
        gpu,
        num_tokens=8,
        num_experts=model.num_experts,
        top_k=model.top_k,
        hidden_size=model.hidden_size,
        intermediate_size=model.moe_intermediate_size,
    )

    return {
        "estimate_ms": round(elapsed_ms, 3),
        "gpu": asdict(gpu),
        "model": {
            "key": model.key,
            "name": model.name,
            "bpw": model.bpw,
            "num_layers": model.num_layers,
            "num_moe_layers": model.num_moe_layers,
            "num_experts": model.num_experts,
            "top_k": model.top_k,
            "hidden_size": model.hidden_size,
            "moe_intermediate_size": model.moe_intermediate_size,
        },
        "memory": {
            "mode": mode,
            "fits_resident": resident_frac >= 0.999,
            "resident_expert_pct": round(resident_frac * 100.0, 1),
            "disk_gb": round(disk_gb, 2),
            "moe_gb": round(model.moe_bytes_gb, 2),
            "non_moe_disk_gb": round(model.non_moe_disk_gb, 2),
            "resident_footprint_gb": round(min_non_moe_gb + resident_moe_gb, 2),
            "usable_pool_gb": round(usable_pool_gb, 2),
            "kv_dtype": kv_dtype,
            "kv_budget_gib": round(kv_budget_gib, 2),
            "kv_tokens": kv_tokens,
            "context_tokens": ctx,
            "kv_concurrency_x": round(kv_concurrency, 2),
        },
        "throughput": {
            "prefill_cold_tok_s": prefill_tok_s,
            "decode_no_spec_tok_s": no_spec_tok_s,
            "decode_prose_tok_s": dec_prose,
            "decode_code_tok_s": dec_code,
            "decode_structured_tok_s": dec_struct,
            "concurrency": concurrency_tok_s,
        },
        "plan": {
            "summary": plan.summary_line(),
            "prefill_chunk": plan.prefill_chunk,
            "v3_prefill_fp8": plan.v3_prefill_fp8,
            "v3_prefill_v45": plan.v3_prefill_v45,
            "v3_prefill_red_bf16": plan.v3_prefill_red_bf16,
            "v3_v45_min_t": plan.v3_v45_min_t,
            "decode_split_k_t8": [sk1_t8, sk2_t8],
            "gemv_max_m": plan.gemv_max_m,
            "int8_mm_max_m": plan.int8_mm_max_m,
            "qsa_fp8_prefill_tile": list(plan.qsa_fp8_prefill_tile),
            "dflash_schedule": schedule,
            "dflash_hot_vocab": plan.dflash_hot_vocab,
        },
    }


def format_estimate_report(est: dict[str, Any]) -> str:
    """Render a concise, readable terminal report for ``lex4 estimate``."""
    g = est["gpu"]
    m = est["model"]
    mem = est["memory"]
    tp = est["throughput"]
    pl = est["plan"]
    pf = tp["prefill_cold_tok_s"]
    conc = tp["concurrency"]

    lines = [
        f"Lex4 Physics Estimator  ({est['estimate_ms']:.2f} ms, zero autotuning)",
        f"  GPU   : {g['name']} | sm_{g['cc_major']}{g['cc_minor']} | {g['sm_count']} SMs | "
        f"{g['smem_per_sm_kb']} KB SMEM | {g['mem_bw_gbps']:.0f} GB/s | {g['fp8_tflops']:.0f} TFLOPS FP8",
        f"  Model : {m['name']} | {m['num_moe_layers']}L MoE (E={m['num_experts']}, top-{m['top_k']}, "
        f"H={m['hidden_size']}, I={m['moe_intermediate_size']})",
        "",
        "Memory & KV Headroom:",
        f"  Placement : {mem['mode']} ({mem['resident_expert_pct']:.1f}% experts resident)",
        f"  Footprint : {mem['disk_gb']:.2f} GB disk ({mem['moe_gb']:.2f} GB .lex4 MoE + "
        f"{mem['non_moe_disk_gb']:.2f} GB non-MoE) -> {mem['resident_footprint_gb']:.2f} GB live",
        f"  KV Cache  : {mem['kv_budget_gib']:.2f} GiB ({mem['kv_dtype']}) -> "
        f"{mem['kv_tokens']:,} tokens ({mem['kv_concurrency_x']:.2f}x @ {mem['context_tokens']:,} ctx)",
        "",
        "Estimated Throughput (Roofline):",
        f"  Cold Prefill : 8K {pf['8192']:,.0f} | 32K {pf['32768']:,.0f} | "
        f"128K {pf['131072']:,.0f} | 262K {pf['262144']:,.0f} tok/s",
        f"  Decode (B=1) : no-spec {tp['decode_no_spec_tok_s']:.1f} | "
        f"prose {tp['decode_prose_tok_s']:.1f} | code {tp['decode_code_tok_s']:.1f} | "
        f"structured {tp['decode_structured_tok_s']:.1f} tok/s",
        f"  Concurrency  : "
        f"C1 {conc['1']['aggregate_tok_s']:.1f} | "
        f"C2 {conc['2']['aggregate_tok_s']:.1f} | "
        f"C4 {conc['4']['aggregate_tok_s']:.1f} | "
        f"C8 {conc['8']['aggregate_tok_s']:.1f} agg tok/s",
        "",
        "Auto-Selected Zero-Env-Var Physics Plan:",
        f"  {pl['summary']}",
        f"  DFlash2 schedule: {pl['dflash_schedule']}",
    ]
    return "\n".join(lines)
