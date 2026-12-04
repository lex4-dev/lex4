"""Lex4 core Blackwell MoE engine, `.lex4` binary format, Trellis-L14 encoder, and NVMe O_DIRECT pager."""
from __future__ import annotations

from .format import MAGIC, TIER_SPECS, write_v4_layer

__all__ = [
    "MAGIC",
    "TIER_SPECS",
    "write_v4_layer",
]
