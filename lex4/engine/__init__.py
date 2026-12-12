"""Lex4 core multi-architecture MoE engine, `.lex4` binary format, Trellis-L14 encoder, and NVMe O_DIRECT pager."""
from __future__ import annotations

__all__ = [
    "MAGIC",
    "TIER_SPECS",
    "write_v4_layer",
]


def __getattr__(name: str):
    if name in __all__:
        from . import format as _fmt

        return getattr(_fmt, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
