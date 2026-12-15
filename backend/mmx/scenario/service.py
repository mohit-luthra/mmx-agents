"""Scenario planning service: run, save, list. Same functions for the UI form, the Scenario Agent and the CLI."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from typing import Any

from mmx.contracts.scenario import ScenarioRequest, ScenarioResult
from mmx.core.errors import AppError, ErrorCode
from mmx.core.storage import RunStore, atomic_write_text, get_store, now_iso
from mmx.model.artifacts import Artifacts, active
from mmx.scenario.optimizer import Optimizer
from mmx.scenario.simulator import PlanSimulator

_sims: dict[tuple[str, str], PlanSimulator] = {}
_lock = threading.Lock()


def simulator(a: Artifacts) -> PlanSimulator:
    key = (a.run_id, a.model_id)
    with _lock:
        if key not in _sims:
            _sims[key] = PlanSimulator(a, roi_rows=a.results()["roi"])
        return _sims[key]


class ScenarioService:
    def __init__(self, store: RunStore | None = None) -> None:
        self.store = store or get_store()

    def _dir(self, run_id: str):
        d = self.store.run_dir(run_id) / "scenarios"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def basis(self, run_id: str) -> dict[str, Any]:
        a = active(run_id, self.store)
        sim = simulator(a)
        return {"model_id": a.model_id, "basis": sim.basis(), "brands": sorted({c.brand for c in sim.channels}),
                "channels": [{"key": c.key, "brand": c.brand, "media": c.media, "pot": c.pot, "kind": c.kind,
                              "cell": a.d.cells[c.cell] if c.cell is not None else None, "spend": c.spend,
                              "weekly_cap_multiplier": c.weekly_cap_mult, "label": c.label} for c in sim.channels],
                "basis_revenue_by_brand": {b: float(sim.base_rev[:, i].mean()) for i, b in enumerate(a.d.brands)}}

    def run(self, run_id: str, req: ScenarioRequest, source: str = "deterministic") -> ScenarioResult:
        a = active(run_id, self.store)
        sim = simulator(a)
        try:
            out = Optimizer(sim, req).run()
        except ValueError as exc:
            raise AppError(ErrorCode.VALIDATION, str(exc), fix="Choose a brand with media spend in the plan quarter.") from exc
        res = ScenarioResult(scenario_id=datetime.now().strftime("s%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4], run_id=run_id, model_id=a.model_id,
                             created_at=now_iso(), request=req, basis=sim.basis(), source=source, **out)
        atomic_write_text(self._dir(run_id) / f"{res.scenario_id}.json", res.model_dump_json())
        return res

    def frontier(self, run_id: str, brands: list[str] | None = None) -> dict[str, Any]:
        """Budget frontier: for each total budget (0.2x to 1.5x last year's quarter), the best allocation and its
        expected contribution profit; net profit = contribution profit - media spend. Cached per model."""
        a = active(run_id, self.store)
        key = ",".join(sorted(brands or []))
        f = a.mdir / f"frontier_{key or 'all'}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
        sim = simulator(a)
        pts = []
        for scale in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5]:
            req = ScenarioRequest(mode="portfolio", brands=brands or [], budget_change_pct=(scale - 1) * 100, lower=0.0, upper=2.5,
                                  enforce_weekly_cap=False, allow_pot_moves=True, starts=2)
            out = Optimizer(sim, req).run()
            if out["status"] != "optimal":
                continue
            o, t = out["outcome"], out["totals"]
            spend = float(t["new_spend"])
            pts.append({"scale": scale, "spend": spend, "profit": o["profit_plan_mean"], "net": o["profit_plan_mean"] - spend,
                        "profit_gain_p05": o["incremental_profit"]["p05"], "profit_gain_p95": o["incremental_profit"]["p95"],
                        "revenue": o["revenue_plan"]["mean"]})
        best = max(pts, key=lambda p: p["net"]) if pts else None
        cur = next((p for p in pts if p["scale"] == 1.0), None)
        res = {"model_id": a.model_id, "points": pts, "best": best, "current": cur, "basis": sim.basis(),
               "method": "For each total budget, the profit-optimal allocation (pots may move, channel band 0x to 2.5x, no weekly cap). "
                         "Net = expected contribution profit - media spend. The best budget is where net profit peaks, i.e. where "
                         "marginal profit return falls to 1.0x."}
        atomic_write_text(f, json.dumps(res))
        return res

    def get(self, run_id: str, scenario_id: str) -> ScenarioResult:
        f = self._dir(run_id) / f"{scenario_id}.json"
        if not f.exists():
            raise AppError(ErrorCode.NOT_FOUND, f"Scenario '{scenario_id}' not found")
        return ScenarioResult.model_validate_json(f.read_text(encoding="utf-8"))

    def save(self, run_id: str, scenario_id: str, name: str | None = None, narrative: str | None = None) -> ScenarioResult:
        res = self.get(run_id, scenario_id)
        res.saved = True
        if name:
            res.request.name = name
        if narrative:
            res.narrative = narrative
        atomic_write_text(self._dir(run_id) / f"{scenario_id}.json", res.model_dump_json())
        from mmx.contracts.common import StageStatus

        with self.store.edit(run_id) as st:
            st.stages["scenarios"] = StageStatus.OK
        self.store.append_jsonl(run_id, "actions.jsonl", {"actor": "human", "action": "save_scenario", "scenario_id": scenario_id,
                                                          "name": res.request.name, "headline": res.headline})
        return res

    def list(self, run_id: str, saved_only: bool = True) -> list[ScenarioResult]:
        out = []
        for f in sorted(self._dir(run_id).glob("s*.json"), reverse=True):
            try:
                r = ScenarioResult.model_validate_json(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if r.saved or not saved_only:
                out.append(r)
        return out

    def export(self, run_id: str) -> dict[str, Any]:
        return {"schema_version": "1.0", "run_id": run_id, "created_at": now_iso(),
                "scenarios": [json.loads(r.model_dump_json()) for r in self.list(run_id)]}
