"""Replay the recipe on raw files and run validators. Pure functions of run state."""

from __future__ import annotations

import traceback

from mmx.contracts.common import Severity
from mmx.contracts.issues import Issue
from mmx.contracts.runs import RunState
from mmx.core.hashing import hash_obj
from mmx.core.logging import get_logger
from mmx.core.registry import discover
from mmx.core.storage import RunStore
from mmx.data.working import WorkingSet
from mmx.fixes import FIXES
from mmx.validators import VALIDATORS

log = get_logger(__name__)
_discovered = False


def ensure_plugins() -> None:
    global _discovered
    if not _discovered:
        discover("mmx.validators")
        discover("mmx.fixes")
        _discovered = True


def dataset_version(state: RunState) -> str:
    return hash_obj({"files": [f.sha for f in state.files], "recipe": [s.step_id for s in state.active_recipe()]})


def build_working(store: RunStore, state: RunState) -> WorkingSet:
    ensure_plugins()
    raw = {f.filename: store.read_raw(state.run_id, f.filename) for f in state.files}
    ws = WorkingSet.from_raw(raw, {f.filename: f.role for f in state.files})
    for step in state.active_recipe():
        FIXES.get(step.fix_code).apply(ws, step.params)
    return ws


def validate(ws: WorkingSet) -> list[Issue]:
    ensure_plugins()
    issues: list[Issue] = []
    for key, v in sorted(VALIDATORS.items(), key=lambda kv: getattr(kv[1], "order", 100)):
        try:
            issues.extend(v.run(ws))
        except Exception as exc:  # a broken check never takes the pipeline down
            log.error("validator %s failed: %s", key, traceback.format_exc())
            issues.append(Issue(
                issue_id=f"internal:{key}", validator=key, title=f"Check '{key}' could not run",
                message=f"{type(exc).__name__}: {exc}", severity=Severity.WARN,
            ))
    ack = set(ws.notes.get("acknowledged", []))
    return [i for i in issues if i.issue_id not in ack]
