"""Run store: per-run folder on disk.

data/runs/<run_id>/
  raw/            immutable copies of the files as received (never modified)
  state.json      run state, source of truth (atomic writes)
  actions.jsonl   append-only action + approval log
  llm_audit.jsonl every LLM payload/response
  truth/          sealed truth (synthetic runs only; never readable via agent tools)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from mmx.contracts.runs import RunState
from mmx.core.config import get_settings
from mmx.core.errors import AppError, ErrorCode

_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()
_raw_cache: dict[tuple[str, str, int], pd.DataFrame] = {}


def _lock_for(run_id: str) -> threading.RLock:
    with _locks_guard:
        return _locks.setdefault(run_id, threading.RLock())


_RETRIES, _WAIT_S = 60, 0.05  # up to ~3 s


def _retry(fn):
    """Windows refuses to replace or open a file that another process has open at that instant
    (the UI polls state and status files every few seconds). Retry briefly instead of failing."""
    for i in range(_RETRIES):
        try:
            return fn()
        except PermissionError:
            if i == _RETRIES - 1:
                raise
            time.sleep(_WAIT_S * (1 + i % 4))


def read_text(path: Path) -> str:
    return _retry(lambda: Path(path).read_text(encoding="utf-8"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        _retry(lambda: os.replace(tmp, path))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or get_settings().runs_dir
        self.root.mkdir(parents=True, exist_ok=True)

    # --- paths ---
    def run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def raw_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "raw"

    def truth_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "truth"

    # --- state ---
    def exists(self, run_id: str) -> bool:
        return (self.run_dir(run_id) / "state.json").exists()

    def load(self, run_id: str) -> RunState:
        p = self.run_dir(run_id) / "state.json"
        if not p.exists():
            raise AppError(ErrorCode.NOT_FOUND, f"Run '{run_id}' not found", fix="Create a run first.")
        return RunState.model_validate_json(read_text(p))

    def save(self, state: RunState) -> None:
        state.updated_at = now_iso()
        atomic_write_text(self.run_dir(state.run_id) / "state.json", state.model_dump_json(indent=2))

    @contextmanager
    def edit(self, run_id: str) -> Iterator[RunState]:
        """Load-modify-save under a per-run lock."""
        lock = _lock_for(run_id)
        if not lock.acquire(timeout=30):
            raise AppError(ErrorCode.RUN_LOCKED, "Run is busy", fix="Retry in a few seconds.")
        try:
            state = self.load(run_id)
            yield state
            self.save(state)
        finally:
            lock.release()

    def list_runs(self) -> list[RunState]:
        out = []
        for d in sorted(self.root.iterdir(), reverse=True):
            if (d / "state.json").exists():
                try:
                    out.append(self.load(d.name))
                except Exception:  # corrupt run is skipped, never crashes the list
                    continue
        return out

    # --- logs ---
    def append_jsonl(self, run_id: str, name: str, record: dict[str, Any]) -> None:
        p = self.run_dir(run_id) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        with _lock_for(run_id), open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": now_iso(), **record}, default=str) + "\n")

    def read_jsonl(self, run_id: str, name: str) -> list[dict[str, Any]]:
        p = self.run_dir(run_id) / name
        if not p.exists():
            return []
        return [json.loads(line) for line in read_text(p).splitlines() if line.strip()]

    # --- raw files (immutable) ---
    def write_raw(self, run_id: str, filename: str, df: pd.DataFrame) -> str:
        """Write once; returns the SHA-256 (16 hex) of the stored bytes."""
        p = self.raw_dir(run_id) / filename
        if p.exists():
            raise AppError(ErrorCode.VALIDATION, f"Raw file '{filename}' already exists and is immutable")
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        os.chmod(p, 0o444)  # read-only on disk as well
        return self.raw_sha(run_id, filename)

    def raw_sha(self, run_id: str, filename: str) -> str:
        return hashlib.sha256((self.raw_dir(run_id) / filename).read_bytes()).hexdigest()[:16]

    def read_raw(self, run_id: str, filename: str) -> pd.DataFrame:
        p = self.raw_dir(run_id) / filename
        if not p.exists():
            raise AppError(ErrorCode.NOT_FOUND, f"Raw file '{filename}' not found")
        key = (run_id, filename, p.stat().st_mtime_ns)
        df = _raw_cache.get(key)
        if df is None:
            df = pd.read_csv(p)
            if len(_raw_cache) > 64:
                _raw_cache.clear()
            _raw_cache[key] = df
        return df.copy()

    def raw_files(self, run_id: str) -> list[str]:
        d = self.raw_dir(run_id)
        return sorted(p.name for p in d.glob("*.csv")) if d.exists() else []


_store: RunStore | None = None


def get_store() -> RunStore:
    global _store
    if _store is None:
        _store = RunStore()
    return _store
