"""Environment helper supporting both clean `LEX4_*` and backward-compatible `LEXICON_*` variables."""
from __future__ import annotations

import os


def env_get(primary: str, legacy: str | None = None, default: str = "") -> str:
    """Return `LEX4_*` if set, falling back to legacy `LEXICON_*`, then `default`."""
    val = os.environ.get(primary)
    if val is not None:
        return val
    if legacy is not None:
        val = os.environ.get(legacy)
        if val is not None:
            return val
    return default


def env_opt(primary: str, legacy: str | None = None) -> str | None:
    """Like `env_get`, returning `None` if neither variable is set."""
    val = os.environ.get(primary)
    if val is not None:
        return val
    if legacy is not None:
        return os.environ.get(legacy)
    return None
