"""Portable, versioned JSON outputs (design 12) and adoption views (design 20).

Every file carries schema_version, run_id, created_at. Any dashboard can run what-ifs from the
response-curve grids in results_bundle.json without the model or an LLM.
"""

from __future__ import annotations

import json
from typing import Any

from mmx.core.errors import AppError, ErrorCode
from mmx.core.storage import RunStore, get_store, now_iso
from mmx.model import outputs
from mmx.model.artifacts import active
from mmx.model.shapley import REFERENCE_LEVELS
from mmx.tools.insight_tools import decision_label

SCHEMA = "1.0"

PRIORS = [
    {"parameter": "log beta (national media)", "prior": "Normal(type mean, type tau x z); type mean ~ Normal(log 0.05, 1); tau ~ HalfNormal(0.5)",
     "note": "pooled across brands by media type; wide-prior flag doubles the spread"},
    {"parameter": "adstock decay lambda", "prior": "Beta(2, 2)", "note": "normalised geometric, 8 lags"},
    {"parameter": "Hill ec50 / slope", "prior": "LogNormal(0, 0.4) / LogNormal(log 1.5, 0.25)", "note": "exposure scaled by mean of non-zero weeks"},
    {"parameter": "sales-channel deviation eta", "prior": "Normal(0, 1) x HalfNormal(0.15)", "note": "cell weights have a sales-weighted mean of 1"},
    {"parameter": "retail media beta", "prior": "HalfNormal(0.1)", "note": "own sales channel only"},
    {"parameter": "umbrella halo", "prior": "HalfNormal(0.03)", "note": "cross-brand"},
    {"parameter": "price elasticity", "prior": "Normal(-1, 0.75)", "note": "sign checked on the scorecard"},
    {"parameter": "distribution (log WD)", "prior": "Normal(0.5, 0.5)", "note": ""},
    {"parameter": "TPR / post-promo dip / display", "prior": "Normal(1, 1) / Normal(-0.3, 0.5) / Normal(0.05, 0.1)", "note": ""},
    {"parameter": "outlier share p", "prior": "Beta(1, 19); kappa fixed at 3", "note": "two-component Gaussian mixture, cross-channel correlation LKJ(4)"},
    {"parameter": "launch brand", "prior": "borrows beta / adstock / saturation from its parent brand", "note": "results labelled 'borrowed'"},
]

LIMITATIONS = [
    "MMM is observational: effects are associations adjusted for the controls in the model, not experiments.",
    "Channels flighted together (e.g. TV and YouTube) cannot be fully separated from history; calibration or geo tests resolve this.",
    "Profit metrics use channel contribution margins when supplied; otherwise brand gross margin (flagged).",
    "Response curves beyond 1.2x historical weekly spend are extrapolated and labelled.",
    "Expected sales use the exact mixture expectation; it depends on the error model being right in the tails.",
    "Inside calibration terms, the mixture mean factor (about 1.00x) is omitted; stated here for completeness.",
    "Long-term brand effects beyond the 8-week adstock are not modelled; MMM under-measures brand building.",
]


def _spec_diff(old: dict[str, Any], new: dict[str, Any], data_changed: bool) -> str:
    """Every difference between two model versions, in words (not just the newest version's own change note)."""
    out = []
    if data_changed:
        out.append("new data")
    oc = {c.get("key") for c in old.get("calibrations", [])}
    nc = {c.get("key") for c in new.get("calibrations", [])}
    if nc - oc:
        out.append("calibration added: " + ", ".join(sorted(k for k in nc - oc if k)))
    if oc - nc:
        out.append("calibration removed: " + ", ".join(sorted(k for k in oc - nc if k)))
    labels = {"fourier_order": "seasonality order", "target_accept": "target_accept", "variant": "specification", "mode": "fit mode",
              "holdout_weeks": "held-out weeks", "chains": "chains", "draws": "draws", "tune": "tuning steps"}
    for k, lab in labels.items():
        if old.get(k) != new.get(k) and old.get(k) is not None:
            out.append(f"{lab} {old.get(k)} -> {new.get(k)}")
    return "; ".join(out) or "re-sampled (same specification and data)"


class ExportService:
    def __init__(self, store: RunStore | None = None) -> None:
        self.store = store or get_store()

    def _head(self, run_id: str, model_id: str | None = None) -> dict[str, Any]:
        h = {"schema_version": SCHEMA, "run_id": run_id, "created_at": now_iso()}
        if model_id:
            h["model_id"] = model_id
        return h

    def results_bundle(self, run_id: str) -> dict[str, Any]:
        a = active(run_id, self.store)
        res = a.results()
        roi = []
        for r in res["roi"]:
            roi.append({**r, "decision_label": decision_label(r),
                        "breakeven_labels": {"roas": f"breakeven ROAS {r['breakeven_roas']:.2f} (1 / effective margin)" if r.get("breakeven_roas") else None,
                                             "profit_return": "breakeven 1.0x", "mroas": "breakeven 1 / marginal effective margin",
                                             "marginal_profit_return": "breakeven 1.0x"}})
        try:
            decomp = outputs.decomposition(a)
        except Exception as exc:  # derived; never block the bundle
            decomp = {"error": str(exc)}
        return {**self._head(run_id, a.model_id), "provenance": self._provenance(a), "roi": roi, "response_curves": res["curves"],
                "brands": res["brands"], "decomposition": decomp,
                "recovery_vs_sealed_truth": res.get("recovery"), "recovery_note": "synthetic runs only: true values come from the sealed truth file"}

    def _provenance(self, a) -> dict[str, Any]:
        st = a.status
        return {"model_id": a.model_id, "mode": a.spec.get("mode"), "variant": a.spec.get("variant"), "certified": bool(st.get("certified")),
                "dataset_version": st.get("dataset_version"), "spec_hash": st.get("spec_hash"), "data_fingerprint": st.get("data_fingerprint"),
                "library_versions": st.get("library_versions", {}), "seed": a.spec.get("seed"), "fitted_at": st.get("finished_at")}

    def model_card(self, run_id: str) -> dict[str, Any]:
        a = active(run_id, self.store)
        st = a.status
        d = a.d
        return {**self._head(run_id, a.model_id), "provenance": self._provenance(a), "spec": a.spec, "priors": PRIORS,
                "calibrations": a.spec.get("calibrations", []), "scorecard": st.get("scorecard", []),
                "decomposition_rule": {"method": "grouped Shapley on the original revenue scale", "reference_levels": REFERENCE_LEVELS,
                                       "price_reference": "reference price per brand x channel = net price / price index"},
                "margins": {"source": d.margin_source, "by_brand_channel": {b: dict(zip(d.cells, map(float, d.margin[i]))) for i, b in enumerate(d.brands)}},
                "channel_weight_sources": d.share_source, "parent_brands": d.parent, "notes": st.get("notes", []), "limitations": LIMITATIONS,
                "seeds": {"sampler": a.spec.get("seed"), "optimizer_crn": 11, "optimizer_verify": 29, "decomposition": "brand index"}}

    def dataset_manifest(self, run_id: str) -> dict[str, Any]:
        st = self.store.load(run_id)
        return {**self._head(run_id), "kind": st.kind.value, "seed": st.seed, "synth_mode": st.synth_mode,
                "files": [json.loads(f.model_dump_json()) for f in st.files],
                "recipe": [json.loads(s.model_dump_json()) for s in st.active_recipe()],
                "panel": json.loads(st.panel.model_dump_json()) if st.panel else None,
                "open_issues": [{"issue_id": i.issue_id, "title": i.title, "severity": i.severity.value} for i in st.issues]}

    def audit_log(self, run_id: str) -> dict[str, Any]:
        st = self.store.load(run_id)
        return {**self._head(run_id), "actions": self.store.read_jsonl(run_id, "actions.jsonl"),
                "llm_calls": self.store.read_jsonl(run_id, "llm_audit.jsonl"),
                "insights": self.store.read_jsonl(run_id, "insights.jsonl"),
                "agent_runs": [{"agent": r.agent, "status": r.status.value, "started_at": r.started_at, "finished_at": r.finished_at,
                                "iterations": r.iterations, "llm_calls": r.llm_calls, "events": len(r.events)} for r in st.agent_runs]}

    def get(self, run_id: str, name: str) -> dict[str, Any]:
        from mmx.scenario.service import ScenarioService

        fns = {"results_bundle": self.results_bundle, "model_card": self.model_card, "dataset_manifest": self.dataset_manifest,
               "audit_log": self.audit_log, "scenarios": ScenarioService(self.store).export}
        if name not in fns:
            raise AppError(ErrorCode.NOT_FOUND, f"Unknown export '{name}'", detail={"known": list(fns)})
        return fns[name](run_id)

    # ------------------------------------------------------------------ adoption views
    def change_log(self, run_id: str, band: float = 0.25) -> dict[str, Any]:
        """ROAS moves between the active model and the previous completed one (design 20.2)."""
        from mmx.model.service import ModelService

        a = active(run_id, self.store)
        versions = [v for v in ModelService(self.store).list(run_id) if v.status == "completed" and v.model_id != a.model_id]
        prev = next((v for v in versions if v.created_at < a.status.get("created_at", "~")), versions[0] if versions else None)
        if prev is None:
            return {"active": a.model_id, "previous": None, "rows": [], "note": "No earlier completed model to compare with."}
        p = self.store.run_dir(run_id) / "models" / prev.model_id / "results.json"
        old = {r["key"]: r for r in json.loads(p.read_text(encoding="utf-8"))["roi"]} if p.exists() else {}
        reason = _spec_diff(prev.spec.model_dump(mode="json"), a.spec, prev.dataset_version != a.status.get("dataset_version"))
        rows = []
        for r in a.results()["roi"]:
            o = old.get(r["key"])
            if not o or o["roas"]["mean"] <= 0:
                continue
            ch = r["roas"]["mean"] / o["roas"]["mean"] - 1
            rows.append({"key": r["key"], "old_roas": round(o["roas"]["mean"], 2), "new_roas": round(r["roas"]["mean"], 2), "change_pct": round(100 * ch, 1),
                         "flagged": abs(ch) > band, "reason": reason if abs(ch) > band else ""})
        rows.sort(key=lambda x: -abs(x["change_pct"]))
        return {"active": a.model_id, "previous": prev.model_id, "band_pct": band * 100, "rows": rows, "differences": reason,
                "note": f"Moves larger than {band:.0%} are flagged with every difference between the two versions; quick and validation fits "
                        f"also move by sampling noise, so small flagged moves may not be caused by the change itself."}

    def reconcile(self, run_id: str, key: str, platform_roas: float) -> dict[str, Any]:
        """Platform-reported ROAS beside MMM incremental ROAS, with the reasons they differ (design 20.2)."""
        a = active(run_id, self.store)
        r = next((x for x in a.results()["roi"] if x["key"] == key), None)
        if r is None:
            raise AppError(ErrorCode.NOT_FOUND, f"Unknown channel '{key}'")
        q = r["roas"]
        ratio = platform_roas / q["mean"] if q["mean"] > 0 else None
        reasons = [
            "Platforms count conversions that would have happened anyway (no counterfactual); MMM measures only incremental revenue.",
            "Attribution windows and last-click rules credit the platform for demand created by other media (e.g. TV, search on brand terms).",
            "Platforms see only their own tracked, online sales; MMM covers all sales channels, including offline GT and MT.",
            "MMM revenue is net realised price x incremental volume; platform revenue is often gross order value.",
        ]
        within = q["p05"] <= platform_roas <= q["p95"]
        return {"key": key, "platform_roas": platform_roas, "mmm_roas": q, "ratio": round(ratio, 2) if ratio else None,
                "verdict": ("Consistent: the platform figure lies inside the model's 90% interval." if within else
                            f"The platform reports {ratio:.1f}x the model's incremental ROAS." if ratio and ratio > 1 else
                            "The platform reports less than the model's incremental ROAS (unusual: check tracking coverage)."),
                "reasons": reasons, "decision_label": decision_label(r),
                "next_step": "If the gap matters for a budget decision, run a geo holdout test and feed the result back through calibration."}
