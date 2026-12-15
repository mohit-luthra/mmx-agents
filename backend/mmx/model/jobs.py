"""Model fitting in a separate process (spawn), with a timeout.

If the fit crashes or runs out of memory, only the child dies; the API keeps serving.
The child writes status.json through each phase; the parent never blocks on it.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import threading
import time
import os
import traceback
from pathlib import Path
from typing import Any

from mmx.core.storage import atomic_write_text, read_text, now_iso


def _jsonable(o: Any) -> Any:
    """numpy scalars -> Python (a numpy bool must stay a bool, not become 0.0)."""
    import numpy as np

    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


_lock = threading.Lock()
PROCS: dict[str, Any] = {}  # model_id -> child process, so the API can tell a running fit from a dead one
CANCELLED: set[str] = set()  # fits stopped by the user: the watchdog must not overwrite their status


def _status(mdir: Path, **fields: Any) -> None:
    p = mdir / "status.json"
    with _lock:
        cur = json.loads(read_text(p)) if p.exists() else {}
        cur.update(fields)
        atomic_write_text(p, json.dumps(cur, default=_jsonable))


def _progress(mdir: Path, **fields: Any) -> None:
    """Progress updates are informative only: a failed write must never stop the fit."""
    try:
        _status(mdir, **fields)
    except Exception:
        pass


def _heartbeat(mdir: Path, t0: float):
    """Sampling progress -> status.json at most every 5 s. 'last_advance_at' moves only when draws advance, so the API
    can tell a slow fit from a stalled one (alive but no new draws)."""
    state = {"written": 0.0, "done": -1, "advanced": now_iso()}

    def on_progress(info: dict) -> None:
        try:
            now = time.time()
            if info.get("draws_done", 0) != state["done"]:
                state["done"], state["advanced"] = info.get("draws_done", 0), now_iso()
            if now - state["written"] < 5:
                return
            state["written"] = now
            done, total = info.get("draws_done", 0), max(info.get("draws_total", 0), 1)
            phase = (f"sampling: {done:,} of {total:,} draws ({100 * done / total:.0f}%){' · warm-up' if info.get('tuning') else ''}"
                     f" · {info.get('divergences', 0)} divergent")
            _progress(mdir, phase=phase, elapsed_s=round(now - t0, 1),
                      sampling={**info, "last_advance_at": state["advanced"], "heartbeat_at": now_iso()})
        except Exception:
            pass

    return on_progress


def run_fit(run_dir: str, model_id: str) -> None:
    """Child-process entry point. Imports heavy libraries here, not in the API process."""
    mdir = Path(run_dir) / "models" / model_id
    t0 = time.time()
    try:
        import numpy as np
        import pandas as pd

        from mmx.core.registry import discover
        from mmx.model.data import build_model_data
        from mmx.model.engines import ENGINES
        from mmx.model.posterior import extract
        from mmx.model.roi import compute, recovery
        from mmx.model.scorecard import build_scorecard, certifies

        spec = json.loads((mdir / "spec.json").read_text(encoding="utf-8"))
        _status(mdir, status="running", phase="preparing data", started_at=now_iso(), pid=os.getpid())
        margins = pd.read_csv(Path(run_dir) / "raw" / "margins.csv") if (Path(run_dir) / "raw" / "margins.csv").exists() else None
        d = build_model_data(Path(run_dir) / "panel", margins, spec.get("parent_brands"), spec.get("fourier_order", 2))
        holdout = None
        if spec.get("holdout_weeks", 0) > 0:
            holdout = np.zeros_like(d.obs)
            holdout[:, -spec["holdout_weeks"]:] = True
            full_obs = d.obs.copy()
            d.obs = d.obs & ~holdout
        discover("mmx.model.engines")
        engine = ENGINES.get(spec.get("engine", "pymc_hier"))
        fit_spec = dict(spec)
        if spec.get("variant") == "fallback":
            fit_spec.update(pooling=False, likelihood="gaussian")
        _progress(mdir, phase="compiling and sampling (the first fit on a new machine compiles for several minutes)", elapsed_s=round(time.time() - t0, 1),
                  sampling_started_at=now_iso())
        ts = time.time()
        trace = engine.fit(d, fit_spec, progress=_heartbeat(mdir, t0))
        sampler_s = time.time() - ts
        _progress(mdir, phase="computing ROI and scorecard", elapsed_s=round(time.time() - t0, 1), sampler_s=round(sampler_s, 1))
        if holdout is not None:
            d.obs = full_obs
        p = extract(trace, d, max_draws=200, seed=spec.get("seed", 1))
        np.savez_compressed(mdir / "draws.npz", **p)
        roi_draws: dict = {}
        res = compute(p, d, roi_draws)
        np.savez_compressed(mdir / "roi_draws.npz", **roi_draws)
        truth_p = Path(run_dir) / "truth" / "sealed_truth.json"
        if truth_p.exists():
            truth = json.loads(truth_p.read_text(encoding="utf-8"))
            res["recovery"] = recovery(res, truth)
            res["recovery_mode"] = truth.get("mode")
        full_fit = spec.get("mode") == "full"
        rows = build_scorecard(trace, p, d, res, holdout, full_fit)
        atomic_write_text(mdir / "results.json", json.dumps({"model_id": model_id, **res}, default=_jsonable))
        try:  # decomposition is derived; a failure here never fails the fit (it is recomputed on demand)
            _progress(mdir, phase="Shapley decomposition", elapsed_s=round(time.time() - t0, 1))
            from mmx.model.shapley import decompose

            summ, arrays = decompose(p, d)
            np.savez_compressed(mdir / "decomposition_draws.npz", **arrays)
            atomic_write_text(mdir / "decomposition.json", json.dumps(summ, default=_jsonable))
        except Exception:
            (mdir / "decomposition_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        import arviz
        import nutpie
        import pymc
        _status(mdir, status="completed", phase="done", finished_at=now_iso(), elapsed_s=round(time.time() - t0, 1),
                sampler_s=round(sampler_s, 1), data_fingerprint=d.fingerprint(), notes=d.notes,
                scorecard=[r.model_dump() for r in rows], certified=certifies(rows, full_fit),
                library_versions={"pymc": pymc.__version__, "nutpie": nutpie.__version__, "arviz": arviz.__version__,
                                  "numpy": np.__version__, "pandas": pd.__version__})
    except Exception as exc:
        (mdir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        _status(mdir, status="failed", phase="failed", error=f"{type(exc).__name__}: {exc}", finished_at=now_iso(),
                elapsed_s=round(time.time() - t0, 1))


def _error_tail(mdir: Path) -> str | None:
    f = mdir / "error.log"
    if not f.exists():
        return None
    lines = [x for x in read_text(f).strip().splitlines() if x.strip()]
    return lines[-1][:300] if lines else None


def process_state(model_id: str) -> str:
    """alive | exited | unknown (unknown = started by an earlier server process, e.g. before a reload)."""
    proc = PROCS.get(model_id)
    if proc is None:
        return "unknown"
    return "alive" if proc.is_alive() else "exited"


def launch(run_dir: Path, model_id: str, timeout_s: float) -> None:
    """Start the child process and a watchdog thread that enforces the timeout."""
    # One BLAS / OpenMP thread per process: nutpie already runs chains on their own threads, and on many-core
    # Windows laptops the default (all cores per chain) oversubscribes the CPU and slows sampling many times over.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=run_fit, args=(str(run_dir), model_id), daemon=True, name=f"fit-{model_id}")
    proc.start()
    mdir = run_dir / "models" / model_id
    PROCS[model_id] = proc

    def watchdog() -> None:
        proc.join(timeout_s)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
            _status(mdir, status="failed", phase="failed", error=f"Timed out after {int(timeout_s)} s; showing the last saved model instead",
                    finished_at=now_iso())
        elif model_id not in CANCELLED:
            st = json.loads(read_text(mdir / "status.json"))
            if st.get("status") not in ("failed", "completed"):
                err = _error_tail(mdir) or f"Fit process exited with code {proc.exitcode} without reporting (possibly out of memory)"
                _status(mdir, status="failed", phase="failed", error=err, finished_at=now_iso())

    threading.Thread(target=watchdog, daemon=True, name=f"watch-{model_id}").start()


def stop(run_dir: Path, model_id: str) -> bool:
    """Stop a running fit at the user's request. Returns False if there was nothing to stop."""
    mdir = Path(run_dir) / "models" / model_id
    proc = PROCS.get(model_id)
    stopped = False
    CANCELLED.add(model_id)
    if proc is not None and proc.is_alive():
        proc.terminate()
        proc.join(10)
        stopped = True
    else:  # started by an earlier server process: stop it by the pid it recorded
        try:
            st = json.loads(read_text(mdir / "status.json"))
            pid = int(st.get("pid") or 0)
            if st.get("status") == "running" and pid > 0:
                import signal

                os.kill(pid, signal.SIGTERM)
                stopped = True
        except (OSError, ValueError, KeyError):
            stopped = False
    if stopped:
        _status(mdir, status="failed", phase="stopped", error="Stopped by you. Saved models are unaffected; start the fit again when ready.",
                finished_at=now_iso())
    return stopped
