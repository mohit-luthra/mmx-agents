"""Model layer: maths, data prep, a tiny real fit, ROI and the scorecard."""

import numpy as np
import pytest

from mmx.contracts.common import Actor, Tier
from mmx.model.math import geo_weights, lag_matrix, media_effect, mixture_mean_factor


def test_mixture_expectation_matches_monte_carlo():
    rng = np.random.default_rng(0)
    var, p, kappa = 0.04, 0.05, 3.0
    out = rng.random(400_000) < p
    eps = rng.normal(0, np.sqrt(var), out.size) * np.where(out, kappa, 1.0)
    assert abs(np.exp(eps).mean() - mixture_mean_factor(var, p, kappa)) < 2e-3


def test_adstock_is_normalised_and_causal():
    w = geo_weights(np.array([0.6]))[0]
    assert abs(w.sum() - 1) < 1e-12
    x = np.zeros(20); x[5] = 1.0
    a = (geo_weights(np.array([0.6])) @ lag_matrix(x).T)[0]
    assert a[:5].sum() == 0 and abs(a.sum() - 1) < 1e-9  # nothing before the spend; total effect preserved
    h = media_effect(lag_matrix(np.ones(30)), np.array([0.5]), np.array([1.0]), np.array([1.5]))
    assert np.all((h >= 0) & (h <= 1))


def _ready_run(svc, seed):
    st = svc.create_synthetic(seed)
    for _ in range(60):
        st = svc.get(st.run_id)
        todo = [i for i in st.issues if i.candidates]
        if not todo:
            break
        i = todo[0]
        if i.candidates[0].tier != Tier.MEANING:
            svc.apply_mechanical(st.run_id, i.issue_id, 0, Actor.HUMAN)
        else:
            p = svc.propose(st.run_id, i.issue_id, 0, Actor.HUMAN)
            _, tok = svc.approve(st.run_id, p.proposal_id, "t")
            svc.apply_approved(st.run_id, p.proposal_id, tok)
    return svc.build_panel(st.run_id)


def test_model_data_respects_grain_and_shares(svc):
    import pandas as pd

    from mmx.model.data import build_model_data

    st = _ready_run(svc, 61)
    rd = svc.store.run_dir(st.run_id)
    d = build_model_data(rd / "panel", pd.read_csv(rd / "raw" / "margins.csv"), {"E": "D"})
    assert np.allclose(d.share.sum(1), 1.0)
    assert d.share_source["E"].startswith("prior-derived")
    assert all(m.cell is None for m in d.national) and all(m.cell for m in d.retail)
    nat_total = sum(m.spend.sum() for m in d.national) + (d.halo.spend.sum() if d.halo else 0) + d.spend_outside_window
    assert abs(nat_total - st.panel.spend_panel_total) / st.panel.spend_panel_total < 1e-6  # spend counted once


@pytest.mark.slow
def test_tiny_fit_roi_and_scorecard(svc):
    import pandas as pd

    from mmx.model.data import build_model_data
    from mmx.model.engines.pymc_hier import PymcHierarchical
    from mmx.model.posterior import extract
    from mmx.model.roi import compute
    from mmx.model.scorecard import build_scorecard, certifies

    st = _ready_run(svc, 62)
    rd = svc.store.run_dir(st.run_id)
    d = build_model_data(rd / "panel", pd.read_csv(rd / "raw" / "margins.csv"), {"E": "D"})
    tr = PymcHierarchical().fit(d, {"draws": 30, "tune": 30, "chains": 1, "pooling": False, "likelihood": "gaussian"})
    p = extract(tr, d, 30)
    res = compute(p, d)
    national = [r for r in res["roi"] if r["level"] == "brand"]
    assert national and all(r["roas"]["mean"] >= 0 for r in national)
    assert all(r["breakeven_roas"] is None or r["breakeven_roas"] > 1 for r in national)  # 1 / margin with margin < 1
    rows = build_scorecard(tr, p, d, res, None, full_fit=False)
    assert not certifies(rows, full_fit=False)  # a quick fit never certifies ROI
