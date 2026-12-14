from __future__ import annotations

from enum import Enum


class Tier(int, Enum):
    """Action risk tier. Gates are about *meaning*, not undo (raw data is immutable)."""

    READ_ONLY = 0  # auto
    MECHANICAL = 1  # auto + logged + undo; needs deterministic proof
    MEANING = 2  # human approval of exact parameters


class Severity(str, Enum):
    INFO = "info"
    WARN = "warn"
    BLOCKER = "blocker"


class StageStatus(str, Enum):
    PENDING = "pending"
    OK = "ok"
    WARN = "warn"
    BLOCKED = "blocked"
    RUNNING = "running"


class Source(str, Enum):
    """Provenance badge carried by every agent/LLM output."""

    LIVE = "live"
    REPLAY = "replay"
    FALLBACK = "fallback"
    DETERMINISTIC = "deterministic"


class Actor(str, Enum):
    AGENT = "agent"
    HUMAN = "human"
    SYSTEM = "system"
