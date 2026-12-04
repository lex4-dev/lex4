"""Hardware & RAM/context presets for single-node Lex4 `.lex4` serving (DGX Spark 128 GB default)."""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MODEL_REPO = "Lex4-dev/GLM-5.3-Flash-LEX4-3.5bpw"
DEFAULT_DRAFTER_REPO = "incoai/GLM-5.3-Flash-DFlash2"
DEFAULT_DOCKER_IMAGE = "ghcr.io/lex4-dev/lex4:spark"
DEFAULT_SERVED_NAME = "GLM-5.3-Flash"
DEFAULT_PORT = 8888
DEFAULT_INTERNAL_VLLM_PORT = 8000

GIB = 1024 ** 3


@dataclass(frozen=True)
class Preset:
    """A verified RAM / KV-cache / context configuration for 1x 128 GB DGX Spark."""

    name: str
    summary: str
    cache_budget_gb: float
    kv_cache_gib: float
    max_model_len: int
    max_num_seqs: int
    default_mode: str
    approx_kv_tokens: int
    approx_free_ram_gib: float
    recommended: bool = False

    @property
    def kv_cache_bytes(self) -> int:
        return int(round(self.kv_cache_gib * GIB))


PRESETS: dict[str, Preset] = {
    "balanced": Preset(
        name="balanced",
        summary="Flagship daily driver: 262K context, 83 GB resident experts, ~10 GiB OS headroom",
        cache_budget_gb=83.0,
        kv_cache_gib=8.0,
        max_model_len=262144,
        max_num_seqs=2,
        default_mode="balanced",
        approx_kv_tokens=347000,
        approx_free_ram_gib=9.8,
        recommended=True,
    ),
    "low-ram": Preset(
        name="low-ram",
        summary="Heavy workstation / multi-app headroom (~28-31 GiB free RAM), 262K context, 64 GB experts",
        cache_budget_gb=64.0,
        kv_cache_gib=8.0,
        max_model_len=262144,
        max_num_seqs=2,
        default_mode="balanced",
        approx_kv_tokens=347000,
        approx_free_ram_gib=29.0,
    ),
    "max-quality": Preset(
        name="max-quality",
        summary="Peak warm-cache hit rate (86 GB experts, 64.9% resident), 102K context, ~11 GiB free RAM",
        cache_budget_gb=86.0,
        kv_cache_gib=4.0,
        max_model_len=102400,
        max_num_seqs=2,
        default_mode="balanced",
        approx_kv_tokens=171000,
        approx_free_ram_gib=11.4,
    ),
}

PRESET_ALIASES: dict[str, str] = {
    "balanced": "balanced",
    "default": "balanced",
    "83": "balanced",
    "83gb": "balanced",
    "low-ram": "low-ram",
    "low_ram": "low-ram",
    "low": "low-ram",
    "64": "low-ram",
    "64gb": "low-ram",
    "max-quality": "max-quality",
    "max_quality": "max-quality",
    "quality": "max-quality",
    "max": "max-quality",
    "86": "max-quality",
    "86gb": "max-quality",
}


def compute_kv_gib_for_context(max_model_len: int) -> float:
    """Compute safe FP8 KV cache size (GiB) for GLM-5.3-Flash hybrid sparse+linear attention.

    Empirically calibrated on DGX Spark:
      - 4.0 GiB -> ~171,000 KV tokens (plenty for <= 131,072 context)
      - 8.0 GiB -> ~347,000 KV tokens (1.32x headroom at 262,144 context)
    """
    if max_model_len <= 131072:
        return 4.0
    if max_model_len <= 262144:
        return 8.0
    # Scale smoothly beyond 262K (~3 GiB per 131K tokens + 2 GiB safety margin)
    return round(max(8.0, (max_model_len / 131072.0) * 3.5 + 1.0), 1)


def resolve_preset(
    name: str = "balanced",
    *,
    ram_gb: float | None = None,
    context: int | None = None,
    kv_gib: float | None = None,
    max_num_seqs: int | None = None,
    default_mode: str | None = None,
) -> Preset:
    """Resolve a preset by name/alias and apply any explicit user overrides cleanly."""
    key = PRESET_ALIASES.get(name.strip().lower())
    if key is None:
        valid = ", ".join(PRESETS.keys())
        raise ValueError(f"Unknown preset {name!r}. Choose one of: {valid}")
    base = PRESETS[key]

    eff_ram = float(ram_gb) if ram_gb is not None else base.cache_budget_gb
    eff_ctx = int(context) if context is not None else base.max_model_len
    if eff_ram < 24.0 or eff_ram > 112.0:
        raise ValueError(f"--ram-gb must be between 24 and 112 GB on a 128 GB node (got {eff_ram})")
    if eff_ctx < 4096 or eff_ctx > 524288:
        raise ValueError(f"--context must be between 4096 and 524288 tokens (got {eff_ctx})")

    if kv_gib is not None:
        eff_kv = float(kv_gib)
    elif context is not None:
        eff_kv = compute_kv_gib_for_context(eff_ctx)
    else:
        eff_kv = base.kv_cache_gib

    # Guard unified-memory headroom on 128 GB Spark (non-expert + CUDA + drafter ~24-26 GiB)
    if eff_ram + eff_kv > 96.0:
        raise ValueError(
            f"Requested --ram-gb ({eff_ram:.1f}) + KV ({eff_kv:.1f} GiB) = {eff_ram + eff_kv:.1f} GB "
            f"exceeds safe 96 GB single-Spark unified-memory ceiling. Lower --ram-gb or --context."
        )

    eff_seqs = int(max_num_seqs) if max_num_seqs is not None else base.max_num_seqs
    eff_mode = (default_mode or base.default_mode).strip().lower()
    if eff_mode in ("ultra", "quality", "full", "lossless"):
        eff_mode = "exact"
    if eff_mode not in ("fast", "balanced", "exact"):
        raise ValueError(f"Invalid --mode {default_mode!r}; expected fast, balanced, or exact")

    approx_kv_toks = int(round(eff_kv * 43400))
    approx_free = round(max(1.0, 121.0 - (eff_ram + eff_kv + 20.0)), 1)

    return Preset(
        name=base.name if (ram_gb is None and context is None and kv_gib is None) else f"{base.name}-custom",
        summary=base.summary,
        cache_budget_gb=eff_ram,
        kv_cache_gib=eff_kv,
        max_model_len=eff_ctx,
        max_num_seqs=eff_seqs,
        default_mode=eff_mode,
        approx_kv_tokens=approx_kv_toks,
        approx_free_ram_gib=approx_free,
        recommended=base.recommended and ram_gb is None and context is None,
    )
