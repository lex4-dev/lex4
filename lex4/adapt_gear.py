"""Two-gear fill-ratio adaptive speculative depth controller (`LEXICON_ADAPT_GEAR=1`).

Inert unless ``LEXICON_ADAPT_GEAR=1`` is set.

vLLM's built-in ``AcceptanceLengthController`` sets
``target = floor(mean_num_accepted_tokens + 1.5)``. Because ``mean_num_accepted_tokens``
is bounded above by the current depth ``d``, moderate-acceptance workloads like coding
(``mean_accepted ≈ 2.8`` at ``d=7``) immediately clamp down to ``d=4`` and then get
trapped at ``d=3..4``, losing 6–20% on coding and tool calls even though ``d=2`` gives
a +18.7% lossless speedup on conversational chat (``109 ms/pass`` vs ``148 ms/pass``).

This plugin replaces ``AcceptanceLengthController.observe_batch`` with a clean
two-gear fill-ratio controller (``low`` ↔ ``high``, default ``2 ↔ 7``):

  - In high gear (``d = high``): shift down to ``low`` only when
    ``fill = mean_accepted / mean_draft < down_ratio`` (default ``0.30``).
    Chat (``~20–24%`` fill) shifts immediately to ``d=2`` (``109 ms/pass``, ``+18.7%``),
    while coding (``~41%``), tools (``~59%``), and edits (``~90%``) stay pinned at ``d=7``.
  - In low gear (``d = low``): shift immediately back up to ``high`` as soon as
    ``fill = mean_accepted / mean_draft >= up_ratio`` (default ``0.64``).
    Chat stays in low gear (``~56–59%`` fill), while coding (``~71%``), tools (``~90%``),
    and edits (``~97%``) snap straight back to ``d=7`` within one window (~0.9 s).
"""
from __future__ import annotations

import os
from typing import Any

STATE: dict[str, Any] = {
    "patched": False,
    "config": None,
    "windows": 0,
    "low_windows": 0,
    "high_windows": 0,
    "shifts_down": 0,
    "shifts_up": 0,
    "last_depth": None,
    "last_fill": None,
}


def is_enabled(env=None) -> bool:
    """True when LEX4_ADAPT_GEAR=1 or LEXICON_ADAPT_GEAR=1 is set."""
    src = os.environ if env is None else env
    return src.get("LEX4_ADAPT_GEAR") == "1" or src.get("LEXICON_ADAPT_GEAR") == "1"


def read_config(env=None) -> dict[str, Any]:
    """Parse and validate LEX4_ADAPT_* / LEXICON_ADAPT_* environment variables."""
    src = os.environ if env is None else env
    def _g(k: str, default: str) -> str:
        return src.get(f"LEX4_{k}") or src.get(f"LEXICON_{k}") or default
    low = int(_g("ADAPT_LOW", "2"))
    high = int(_g("ADAPT_HIGH", "7"))
    down_ratio = float(_g("ADAPT_DOWN_RATIO", "0.28"))
    up_ratio = float(_g("ADAPT_UP_RATIO", "0.64"))
    down_instant = float(_g("ADAPT_DOWN_INSTANT", str(min(0.20, down_ratio))))
    up_instant = float(_g("ADAPT_UP_INSTANT", str(max(up_ratio, up_ratio))))
    confirm_down = int(
        src.get("LEX4_ADAPT_CONFIRM_DOWN")
        or src.get("LEXICON_ADAPT_CONFIRM_DOWN")
        or src.get("LEXICON_ADAPT_CONFIRM_WINDOWS")
        or "2"
    )
    confirm_up = int(_g("ADAPT_CONFIRM_UP", "1"))
    if low < 1:
        raise ValueError(f"LEXICON_ADAPT_LOW must be >= 1, not {low}")
    if high <= low:
        raise ValueError(f"LEXICON_ADAPT_HIGH ({high}) must be > LEXICON_ADAPT_LOW ({low})")
    if not (0.0 < down_ratio < 1.0):
        raise ValueError(f"LEXICON_ADAPT_DOWN_RATIO must be in (0, 1), not {down_ratio}")
    if not (0.0 < up_ratio <= 1.0):
        raise ValueError(f"LEXICON_ADAPT_UP_RATIO must be in (0, 1], not {up_ratio}")
    if up_ratio <= down_ratio:
        raise ValueError(
            f"LEXICON_ADAPT_UP_RATIO ({up_ratio}) must be > LEXICON_ADAPT_DOWN_RATIO ({down_ratio})"
        )
    if confirm_down < 1 or confirm_up < 1:
        raise ValueError(f"confirm windows must be >= 1, got down={confirm_down} up={confirm_up}")
    return {
        "low": low,
        "high": high,
        "down_ratio": down_ratio,
        "up_ratio": up_ratio,
        "down_instant": down_instant,
        "up_instant": up_instant,
        "confirm_down": confirm_down,
        "confirm_up": confirm_up,
    }


def active_query_lens(env=None) -> set[int]:
    """The two target decode query lengths (``d + 1``) needed for CUDA graph capture."""
    cfg = read_config(env)
    return {cfg["low"] + 1, cfg["high"] + 1}


def next_gear(
    current: int,
    mean_accepted: float,
    mean_draft: float,
    *,
    low: int,
    high: int,
    down_ratio: float,
    up_ratio: float,
) -> tuple[int, float]:
    """Compute ``(new_depth, fill_ratio)`` for the two-gear controller."""
    fill = (mean_accepted / mean_draft) if mean_draft > 0.0 else 0.0
    if current > low:
        return (low if fill < down_ratio else high), fill
    return (high if fill >= up_ratio else low), fill


def next_gear_hysteresis(
    current: int,
    mean_accepted: float,
    mean_draft: float,
    streak: int,
    *,
    low: int,
    high: int,
    down_ratio: float,
    up_ratio: float,
    down_instant: float = 0.20,
    up_instant: float = 0.64,
    confirm_down: int = 2,
    confirm_up: int = 1,
) -> tuple[int, float, int]:
    """Asymmetric hysteresis transition returning ``(new_depth, fill_ratio, new_streak)``.

    - Clear chat (`fill < down_instant`) snaps DOWN on window #1; borderline coding reasoning dips
      (`down_instant <= fill < down_ratio`) require `confirm_down` consecutive windows so coding
      stays pinned at `d=7`.
    - Recovery to coding/tools (`fill >= up_ratio`, default `confirm_up=1`) snaps UP immediately so
      short tool calls never lose speculative depth!
    """
    fill = (mean_accepted / mean_draft) if mean_draft > 0.0 else 0.0
    if current > low:
        if fill < down_instant:
            return low, fill, 0
        if fill < down_ratio:
            nxt_streak = streak + 1
            if nxt_streak >= confirm_down:
                return low, fill, 0
            return high, fill, nxt_streak
        return high, fill, 0
    if fill >= up_instant:
        return high, fill, 0
    if fill >= up_ratio:
        nxt_streak = streak + 1
        if nxt_streak >= confirm_up:
            return high, fill, 0
        return low, fill, nxt_streak
    return low, fill, 0


def stats() -> dict[str, Any]:
    """Return telemetry snapshot for stats-rank*.json."""
    out: dict[str, Any] = {
        "patched": bool(STATE["patched"]),
        "windows": int(STATE["windows"]),
        "low_windows": int(STATE["low_windows"]),
        "high_windows": int(STATE["high_windows"]),
        "shifts_down": int(STATE["shifts_down"]),
        "shifts_up": int(STATE["shifts_up"]),
        "last_depth": STATE["last_depth"],
        "last_fill": round(STATE["last_fill"], 4) if STATE["last_fill"] is not None else None,
    }
    if STATE["config"] is not None:
        out["config"] = dict(STATE["config"])
    return out


def reset_stats() -> None:
    """Zero window and shift counters (e.g. on hook RESET)."""
    STATE["windows"] = 0
    STATE["low_windows"] = 0
    STATE["high_windows"] = 0
    STATE["shifts_down"] = 0
    STATE["shifts_up"] = 0


def patch(env=None) -> bool:
    """Monkey-patch ``AcceptanceLengthController.observe_batch`` with the two-gear fill-ratio rule.

    Inert unless ``LEXICON_ADAPT_GEAR=1`` is set. Safe to call multiple times.
    """
    if not is_enabled(env):
        return False
    if STATE["patched"]:
        return True
    cfg = read_config(env)
    STATE["config"] = cfg

    from vllm.v1.spec_decode.dynamic.acceptance_length import (
        AcceptanceLengthController,
        AcceptanceLengthUpdate,
    )

    low_cfg = cfg["low"]
    high_cfg = cfg["high"]
    down_ratio = cfg["down_ratio"]
    up_ratio = cfg["up_ratio"]
    down_instant = cfg["down_instant"]
    up_instant = cfg["up_instant"]
    confirm_down = cfg["confirm_down"]
    confirm_up = cfg["confirm_up"]

    def gear_observe_batch(
        self,
        *,
        num_drafts: int,
        num_draft_tokens: int,
        num_accepted_tokens: int,
    ):
        if num_drafts < 0 or num_draft_tokens < 0 or num_accepted_tokens < 0:
            raise ValueError("Speculative decoding counts must be non-negative.")
        if num_accepted_tokens > num_draft_tokens:
            raise ValueError("num_accepted_tokens must not exceed num_draft_tokens.")
        if num_drafts == 0:
            if num_draft_tokens or num_accepted_tokens:
                raise ValueError("Token counts require at least one draft.")
            return None

        # Stale-gear pipeline filter: ignore 1-2 post-shift in-flight steps drafted at the OLD gear
        # so they never corrupt the newly entered gear's fill ratio!
        step_draft_len = num_draft_tokens / num_drafts
        if abs(step_draft_len - self.num_spec_tokens) > 0.25:
            return None

        self._num_observation_steps += 1
        self._num_drafts += num_drafts
        self._num_draft_tokens += num_draft_tokens
        self._num_accepted_tokens += num_accepted_tokens
        if self._num_observation_steps < self.observation_window:
            return None

        mean_acc = self._num_accepted_tokens / self._num_drafts
        mean_draft = self._num_draft_tokens / self._num_drafts
        high = min(high_cfg, self.max_num_spec_tokens)
        low = min(low_cfg, high)
        prev = self.num_spec_tokens
        streak = int(getattr(self, "_lexicon_gear_streak", 0))
        new_depth, fill, new_streak = next_gear_hysteresis(
            prev,
            mean_acc,
            mean_draft,
            streak,
            low=low,
            high=high,
            down_ratio=down_ratio,
            up_ratio=up_ratio,
            down_instant=down_instant,
            up_instant=up_instant,
            confirm_down=confirm_down,
            confirm_up=confirm_up,
        )
        self._lexicon_gear_streak = new_streak
        self.num_spec_tokens = new_depth
        self._reset_window()

        STATE["windows"] += 1
        if new_depth <= low:
            STATE["low_windows"] += 1
        else:
            STATE["high_windows"] += 1
        STATE["last_depth"] = int(new_depth)
        STATE["last_fill"] = float(fill)
        if new_depth < prev:
            STATE["shifts_down"] += 1
            print(
                f"[lexicon_adapt_gear] shift DOWN {prev} -> {new_depth} "
                f"(fill={100.0 * fill:.1f}% < {100.0 * down_ratio:.1f}%, "
                f"mean_acc={mean_acc:.2f}/{mean_draft:.2f})",
                flush=True,
            )
        elif new_depth > prev:
            STATE["shifts_up"] += 1
            print(
                f"[lexicon_adapt_gear] shift UP {prev} -> {new_depth} "
                f"(fill={100.0 * fill:.1f}% >= {100.0 * up_ratio:.1f}%, "
                f"mean_acc={mean_acc:.2f}/{mean_draft:.2f})",
                flush=True,
            )

        return AcceptanceLengthUpdate(
            previous_num_spec_tokens=prev,
            num_spec_tokens=new_depth,
            mean_num_accepted_tokens=mean_acc,
            mean_num_draft_tokens=mean_draft,
        )

    AcceptanceLengthController.observe_batch = gear_observe_batch
    STATE["patched"] = True
    print(
        f"[lexicon_adapt_gear] enabled 2-gear hysteresis controller "
        f"(low={low_cfg}, high={high_cfg}, down<{100.0 * down_instant:.0f}%/{100.0 * down_ratio:.0f}%x{confirm_down}, "
        f"up>={100.0 * up_ratio:.0f}%x{confirm_up})",
        flush=True,
    )
    return True
