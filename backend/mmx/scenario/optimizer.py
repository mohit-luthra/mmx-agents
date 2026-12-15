"""Budget optimizer and goal-seek: 100% deterministic (design 11, 19.3, 19.14, 19.21).

- Objective is contribution PROFIT, averaged over posterior draws (sample-average approximation),
  never revenue. Flexible budgets subtract spend (x hurdle) so the optimizer does not just spend more.
- SLSQP with several starts (current plan + random starts inside the bounds); the best solution is
  re-checked: bounds, budget equalities, equal marginal profit across interior channels, and a
  pairwise "no better neighbour" transfer test.
- Quantiles and P(hit) are computed AFTER optimisation on all draws, never optimised directly.
- Infeasible constraints return 'infeasible' with the binding constraints and the relaxation order
  (weekly cap -> per-channel band -> pot boundaries). Nothing is relaxed silently.
- Probability target: minimum spend with a smooth (sigmoid) chance constraint on posterior-predictive
  draws, common random numbers, then verified on an independent set of predictive draws.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import minimize

from mmx.contracts.scenario import AllocationRow, Check, ScenarioMode, ScenarioRequest
from mmx.scenario.simulator import GRID, PlanSimulator

CRN_SEED, VERIFY_SEED = 11, 29


def _q(x: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(x)), "p05": float(np.percentile(x, 5)), "p10": float(np.percentile(x, 10)),
            "p50": float(np.percentile(x, 50)), "p90": float(np.percentile(x, 90)), "p95": float(np.percentile(x, 95))}


def _pct(p: float) -> str:
    """Same rounding as the UI (half up), so the headline and the KPI tiles never disagree."""
    return f"{int(p * 100 + 0.5)}%"


def _cr(x: float) -> str:
    return f"INR {x / 1e7:,.2f} Cr"


class Optimizer:
    def __init__(self, sim: PlanSimulator, req: ScenarioRequest) -> None:
        self.sim, self.req = sim, req
        all_brands = sorted({c.brand for c in sim.channels})
        self.brands = [b for b in (req.brands or all_brands) if b in all_brands]
        if not self.brands:
            raise ValueError("None of the requested brands has media spend in the plan quarter")
        self.bidx = [sim.d.brands.index(b) for b in self.brands]
        self.warnings: list[str] = []
        self.opt: list[int] = []
        self.excluded: dict[int, str] = {}
        for c in sim.channels:
            if c.brand not in self.brands:
                continue
            if not req.include_weak and c.label != "measured":
                self.excluded[c.idx] = f"{c.label}: held at last year's level (include weakly measured channels to optimise it)"
            else:
                self.opt.append(c.idx)
        self.lo = np.ones(sim.n)
        self.hi = np.ones(sim.n)
        for j in self.opt:
            c = sim.channels[j]
            hi = req.upper
            if req.enforce_weekly_cap:
                hi = min(hi, c.weekly_cap_mult)
            self.lo[j] = req.lower
            self.hi[j] = max(min(hi, GRID[-1]), req.lower)
        self.norm = max(float(sim.profit(np.ones(sim.n))[:, self.bidx].sum(1).mean()), 1.0)

    # ------------------------------------------------------------------ helpers
    def full(self, x: np.ndarray) -> np.ndarray:
        m = np.ones(self.sim.n)
        m[self.opt] = x
        return m

    def scope_profit(self, m: np.ndarray) -> np.ndarray:
        return self.sim.profit(m)[:, self.bidx].sum(1)

    def scope_revenue(self, m: np.ndarray, predictive: int | None = None) -> np.ndarray:
        return self.sim.revenue(m, predictive)[:, self.bidx].sum(1)

    def spend(self, m: np.ndarray) -> float:
        return float(sum(self.sim.channels[j].spend * m[j] for j in range(self.sim.n) if self.sim.channels[j].brand in self.brands))

    def _risk(self, prof: np.ndarray) -> float:
        if self.req.risk == "cvar":
            worst = np.sort(prof)[: max(1, len(prof) // 10)].mean()
            return float(prof.mean() - self.req.risk_lambda * (prof.mean() - worst))
        return float(prof.mean())

    def groups(self) -> dict[str, list[int]]:
        """Budget equality groups for reallocation modes."""
        g: dict[str, list[int]] = defaultdict(list)
        for j in self.opt:
            c = self.sim.channels[j]
            if self.req.mode == ScenarioMode.REALLOCATE_BRAND:
                key = c.brand if self.req.allow_pot_moves else f"{c.brand} · {c.pot}"
            else:
                key = "total" if self.req.allow_pot_moves else c.pot
            g[key].append(j)
        return dict(g)

    # ------------------------------------------------------------------ solve
    def _slsqp(self, fun, x0, cons) -> Any:
        """fun returns (value, gradient); constraints carry their own 'jac'. All gradients are analytic."""
        bounds = [(self.lo[j], self.hi[j]) for j in self.opt]
        return minimize(fun, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-9})

    def _vg(self, x: np.ndarray, kind: str, predictive: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        return self.sim.value_grad(self.full(x), self.bidx, kind, predictive, self.opt)

    def _risk_vg(self, vals: np.ndarray, grads: np.ndarray) -> tuple[float, np.ndarray]:
        """Expected value, or mean - lambda x (mean - CVaR10) with its (sub)gradient."""
        f, g = float(vals.mean()), grads.mean(0)
        if self.req.risk == "cvar":
            k = max(1, len(vals) // 10)
            idx = np.argsort(vals)[:k]
            lam = self.req.risk_lambda
            f = f - lam * (f - float(vals[idx].mean()))
            g = g - lam * (g - grads[idx].mean(0))
        return f, g

    def _starts(self) -> list[np.ndarray]:
        rng = np.random.default_rng(7)
        lo, hi = self.lo[self.opt], self.hi[self.opt]
        out = [np.clip(np.ones(len(self.opt)), lo, hi)]
        for _ in range(max(self.req.starts - 1, 0)):
            out.append(lo + rng.random(len(self.opt)) * (hi - lo))
        return out

    def _multi(self, fun, cons, feas) -> tuple[np.ndarray | None, list[dict[str, float]]]:
        runs = []
        for x0 in self._starts():
            r = self._slsqp(fun, x0, cons)
            x = np.clip(r.x, self.lo[self.opt], self.hi[self.opt])
            runs.append({"x": x, "f": float(fun(x)[0]), "ok": bool(feas(x)), "iters": int(r.nit)})
        good = [r for r in runs if r["ok"]]
        if not good:
            return None, [{"f": r["f"], "ok": r["ok"]} for r in runs]
        best = min(good, key=lambda r: r["f"])
        return best["x"], [{"f": r["f"], "ok": r["ok"], "iters": r["iters"]} for r in runs]

    def run(self) -> dict[str, Any]:
        t0 = time.time()
        mode = self.req.mode
        if mode == ScenarioMode.WHAT_IF:
            m = np.ones(self.sim.n)
            for c in self.sim.channels:
                if c.key in self.req.multipliers:
                    m[c.idx] = float(np.clip(self.req.multipliers[c.key], 0.0, GRID[-1]))
            return self._report(m, "evaluated", [], t0)
        if not self.opt:
            return self._infeasible(["No channel can be optimised: every channel in scope is weakly measured or has no spend in the plan quarter"],
                                    ["Include weakly measured channels", "Choose another brand"], t0)
        if mode in (ScenarioMode.REALLOCATE_BRAND, ScenarioMode.PORTFOLIO, ScenarioMode.CUT):
            return self._reallocate(t0)
        if mode == ScenarioMode.SIZING:
            return self._sizing(t0)
        return self._goal_seek(t0)

    def _reallocate(self, t0: float) -> dict[str, Any]:
        groups = self.groups()
        factor = 1.0
        if self.req.mode == ScenarioMode.PORTFOLIO:
            factor = 1 + self.req.budget_change_pct / 100
        elif self.req.mode == ScenarioMode.CUT:
            factor = 1 - self.req.cut_pct / 100
        sp = self.sim.spend0
        budgets = {g: factor * sp[idx].sum() for g, idx in groups.items()}
        binding = []
        for g, idx in groups.items():
            lo_s, hi_s = float((self.lo[idx] * sp[idx]).sum()), float((self.hi[idx] * sp[idx]).sum())
            if budgets[g] < lo_s * (1 - 1e-9):
                binding.append(f"{g}: budget {_cr(budgets[g])} is below the sum of channel minimums {_cr(lo_s)} (lower bound {self.req.lower:.2f}x)")
            if budgets[g] > hi_s * (1 + 1e-9):
                cap = " and weekly caps" if self.req.enforce_weekly_cap else ""
                binding.append(f"{g}: budget {_cr(budgets[g])} exceeds the sum of channel maximums {_cr(hi_s)} (upper bound {self.req.upper:.2f}x{cap})")
        if binding:
            return self._infeasible(binding, self._relax_order(), t0)
        pos = {j: i for i, j in enumerate(self.opt)}
        cons = []
        for g, idx in groups.items():
            ii = [pos[j] for j in idx]
            jac = np.zeros(len(self.opt)); jac[ii] = sp[idx] / budgets[g]
            cons.append({"type": "eq", "fun": (lambda x, ii=ii, b=budgets[g], s=sp[idx]: (x[ii] * s).sum() / b - 1.0), "jac": (lambda x, jac=jac: jac)})

        def fun(x):
            f, g = self._risk_vg(*self._vg(x, "profit"))
            return -f / self.norm, -g / self.norm
        feas = lambda x: all(abs(c["fun"](x)) < 1e-3 for c in cons)  # noqa: E731
        x, runs = self._multi(fun, cons, feas)
        if x is None:
            return self._infeasible(["The solver could not satisfy the budget constraints from any start"], self._relax_order(), t0)
        m = self.full(x)
        res = self._report(m, "optimal", runs, t0)
        res["checks"] += self._kkt_checks(m, groups, budgets)
        return res

    def _sizing(self, t0: float) -> dict[str, Any]:
        h = self.req.hurdle
        sp = self.sim.spend0[self.opt]

        def fun(x):
            f, g = self._risk_vg(*self._vg(x, "profit"))
            return -(f - h * float((x * sp).sum())) / self.norm, -(g - h * sp) / self.norm
        x, runs = self._multi(fun, [], lambda x: True)
        m = self.full(x)
        res = self._report(m, "optimal", runs, t0)
        at_hi = [self.sim.channels[j].key for j in self.opt if m[j] >= self.hi[j] - 1e-3]
        if at_hi:
            res["warnings"].append(f"{len(at_hi)} channel(s) stopped at their upper bound, not at the hurdle: {', '.join(at_hi[:6])}. "
                                   "The profitable budget may be larger than the bounds allow.")
        res["checks"].append(self._marginal_check(m, target=h))
        return res

    def _goal_seek(self, t0: float) -> dict[str, Any]:
        base = self.scope_revenue(np.ones(self.sim.n))
        target = float(base.mean() * (1 + self.req.target_growth_pct / 100))
        m_hi = self.full(self.hi[self.opt])
        mx = self.scope_revenue(m_hi)
        prob = self.req.target_kind == "probability"
        q = self.req.target_probability
        p_max = float(np.mean(self.scope_revenue(m_hi, VERIFY_SEED) >= target))
        if (not prob and mx.mean() < target) or (prob and p_max < q):
            ach = (mx.mean() / base.mean() - 1) * 100
            why = (f"Even with every optimised channel at its upper bound, expected revenue grows {ach:.1f}%, short of the "
                   f"{self.req.target_growth_pct:.1f}% target") if mx.mean() < target else (
                   f"Even with every optimised channel at its upper bound, P(revenue >= target) is {p_max:.0%}, below the required "
                   f"{q:.0%} (expected growth at that spend: {ach:.1f}%)")
            return self._infeasible([why],
                                    self._relax_order() + ["Lower the target, or plan non-media levers (distribution, price, promo)"], t0,
                                    extra={"target_revenue": target, "max_expected_revenue": float(mx.mean()), "max_growth_pct": float(ach), "p_hit_at_max": p_max})
        notes = []
        if not prob:
            x, runs = self._expected_target(target)
        else:
            x, runs, notes = self._probability_target(target, q, base)
        if x is None:
            return self._infeasible(["The solver could not reach the target from any start"], self._relax_order(), t0)
        m = self.full(x)
        res = self._report(m, "optimal", runs, t0, target=target)
        for n in notes:
            res["checks"].append(Check(name="Probability target verification", status="pass", detail=n))
        return res

    def _expected_target(self, target: float):
        sp = self.sim.spend0[self.opt]
        fun = lambda x: (float((x * sp).sum()) / sp.sum(), sp / sp.sum())  # noqa: E731
        cons = [{"type": "ineq", "fun": lambda x: float(self._vg(x, "revenue")[0].mean()) / target - 1.0,
                 "jac": lambda x: self._vg(x, "revenue")[1].mean(0) / target}]
        return self._multi(fun, cons, lambda x: self.scope_revenue(self.full(x)).mean() >= target * (1 - 1e-4))

    def _probability_target(self, target: float, q: float, base: np.ndarray):
        """Minimum spend such that posterior-predictive P(revenue >= target) >= q.

        Two solvers, both verified on an independent set of predictive draws; the cheaper verified one wins:
        (a) 19.14 smooth chance constraint (sigmoid on predictive draws, common random numbers), warm-started;
        (b) 19.3 shape-then-scale: the minimum-spend shape for an expected target, scaled by bisection until P(hit) >= q.
        """
        sp = self.sim.spend0[self.opt]
        cost = lambda x: float((x * sp).sum())  # noqa: E731
        verify = lambda x: float(np.mean(self.scope_revenue(self.full(x), VERIFY_SEED) >= target))  # noqa: E731
        cands: list[tuple[str, np.ndarray, list]] = []

        # (b) shape-then-scale
        lo_t, hi_t = target, float(self.scope_revenue(self.full(self.hi[self.opt])).mean())
        heur, heur_runs = None, []
        for _ in range(14):
            mid = 0.5 * (lo_t + hi_t)
            x, runs = self._expected_target(mid)
            if x is not None and verify(x) >= q:
                heur, heur_runs, hi_t = x, runs, mid
            else:
                lo_t = mid
            if hi_t - lo_t < 1e-4 * target:
                break
        if heur is not None:
            cands.append(("shape-then-scale heuristic (design 19.3)", heur, heur_runs))

        # (a) smooth chance constraint, warm-started from the expected-target solution and the heuristic
        tau = 0.5 * float(np.std(self.scope_revenue(np.ones(self.sim.n), CRN_SEED)))
        def smooth(x):
            r = self._vg(x, "revenue", CRN_SEED)[0]
            return float(np.mean(1 / (1 + np.exp(-np.clip((r - target) / tau, -50, 50))))) - q

        def smooth_jac(x):
            r, g = self._vg(x, "revenue", CRN_SEED)
            sg = 1 / (1 + np.exp(-np.clip((r - target) / tau, -50, 50)))
            return ((sg * (1 - sg) / tau)[:, None] * g).mean(0)

        warm = [w for w in (self._expected_target(target)[0], heur) if w is not None]
        bounds = [(self.lo[j], self.hi[j]) for j in self.opt]
        for x0 in warm:
            r = minimize(lambda x: (cost(x) / sp.sum(), sp / sp.sum()), x0, jac=True, method="SLSQP", bounds=bounds,
                         constraints=[{"type": "ineq", "fun": smooth, "jac": smooth_jac}], options={"maxiter": 200, "ftol": 1e-9})
            x = np.clip(r.x, self.lo[self.opt], self.hi[self.opt])
            if verify(x) >= q:
                cands.append(("minimum-spend chance constraint (design 19.14)", x, [{"f": cost(x) / sp.sum(), "ok": True, "iters": int(r.nit)}]))
        if not cands:
            return None, [], []
        name, x, runs = min(cands, key=lambda c: cost(c[1]))
        others = [f"{n}: {cost(c) / 1e7:,.2f} Cr" for n, c, _ in cands if n != name]
        notes = [f"Solved by the {name}; verified on independent predictive draws: P(hit) = {verify(x):.2f} >= {q:.2f}."
                 + (f" Alternative verified solution: {others[0]}." if others else "")
                 + (" Not guaranteed minimal." if "heuristic" in name else "")]
        return x, runs, notes

    # ------------------------------------------------------------------ checks and report
    def _relax_order(self) -> list[str]:
        out = []
        if self.req.enforce_weekly_cap:
            out.append("1. Relax the weekly cap (1.2x historical weekly max): extrapolates beyond observed spend levels")
        out.append(f"{len(out) + 1}. Widen the per-channel band (currently {self.req.lower:.2f}x to {self.req.upper:.2f}x)")
        if not self.req.allow_pot_moves:
            out.append(f"{len(out) + 1}. Allow moving money between budget pots (ATL / BTL / digital / retail)")
        return out

    def _infeasible(self, binding, relax, t0, extra=None) -> dict[str, Any]:
        return {"status": "infeasible", "binding": binding, "relaxations": relax, "allocation": self._rows(np.ones(self.sim.n), fast=True),
                "totals": {"current_spend": self.spend(np.ones(self.sim.n))}, "outcome": extra or {}, "checks": [],
                "warnings": ["No allocation satisfies every constraint. Nothing was relaxed automatically."],
                "runtime_s": round(time.time() - t0, 2),
                "headline": "Infeasible: " + binding[0]}

    def _marginal_check(self, m, target=None, groups: dict[str, list[int]] | None = None) -> Check:
        if target is None and groups:
            spreads = []
            for g, idx in groups.items():
                inner = [j for j in idx if self.lo[j] + 1e-3 < m[j] < self.hi[j] - 1e-3]
                if len(inner) >= 2:
                    v = [float(self.sim.channel_mprofit(m, j).mean()) for j in inner]
                    spreads.append((max(v) - min(v), g, min(v), max(v)))
            if not spreads:
                return Check(name="Marginal profit equalisation", status="info",
                             detail="No budget group has two interior channels; channels at bounds need not equalise")
            w = max(spreads)
            if self.req.risk == "cvar":
                return Check(name="Marginal profit equalisation", status="info",
                             detail=f"Risk-aware objective: expected marginal profit need not equalise (widest spread {w[0]:.2f} in {w[1]})")
            return Check(name="Marginal profit equalisation", status="pass" if w[0] < 0.1 else "warn",
                         detail=f"Within each budget group, interior channels' marginal profit per INR differ by at most {w[0]:.2f} "
                                f"(widest: {w[1]}, {w[2]:.2f} to {w[3]:.2f})")
        interior = [j for j in self.opt if self.lo[j] + 1e-3 < m[j] < self.hi[j] - 1e-3]
        if len(interior) < 1:
            return Check(name="Marginal profit equalisation", status="info", detail="Every optimised channel is at a bound; no interior condition to test")
        mp = {self.sim.channels[j].key: float(self.sim.channel_mprofit(m, j).mean()) for j in interior}
        vals = np.array(list(mp.values()))
        if target is not None:
            dev = float(np.max(np.abs(vals - target)))
            return Check(name="Marginal profit return at the hurdle", status="pass" if dev < 0.15 else "warn",
                         detail=f"Interior channels: marginal profit return {vals.min():.2f} to {vals.max():.2f} (hurdle {target:.2f})")
        spread = float(vals.max() - vals.min()) if len(vals) > 1 else 0.0
        return Check(name="Marginal profit equalisation", status="pass" if spread < 0.15 else "warn",
                     detail=f"Interior channels: marginal profit per INR between {vals.min():.2f} and {vals.max():.2f}")

    def _kkt_checks(self, m, groups, budgets) -> list[Check]:
        out = []
        for g, idx in groups.items():
            got = float((m[idx] * self.sim.spend0[idx]).sum())
            out.append(Check(name=f"Budget · {g}", status="pass" if abs(got / budgets[g] - 1) < 1e-3 else "fail",
                             detail=f"{_cr(got)} allocated vs {_cr(budgets[g])} budget"))
        out.append(self._marginal_check(m, groups=groups))
        # pairwise neighbour test: move 2% of the smaller budget from the lowest- to the highest-marginal channel in each group
        base = self._risk(self.scope_profit(m))
        better = 0
        for g, idx in groups.items():
            if len(idx) < 2:
                continue
            mp = {j: float(self.sim.channel_mprofit(m, j).mean()) for j in idx}
            hi_j = max((j for j in idx if m[j] < self.hi[j] - 1e-3), key=lambda j: mp[j], default=None)
            lo_j = min((j for j in idx if m[j] > self.lo[j] + 1e-3), key=lambda j: mp[j], default=None)
            if hi_j is None or lo_j is None or hi_j == lo_j:
                continue
            amt = 0.02 * min(self.sim.spend0[hi_j], self.sim.spend0[lo_j])
            m2 = m.copy(); m2[hi_j] += amt / self.sim.spend0[hi_j]; m2[lo_j] -= amt / self.sim.spend0[lo_j]
            if self._risk(self.scope_profit(m2)) > base * (1 + 1e-4) + 1:
                better += 1
        out.append(Check(name="No better neighbour", status="pass" if better == 0 else "warn",
                         detail="Small budget transfers between channels do not improve expected profit" if better == 0
                         else f"{better} group(s) improved by a small transfer: solution may be a local optimum"))
        return out

    def _rows(self, m, fast=False) -> list[AllocationRow]:
        rows = []
        for c in self.sim.channels:
            if c.brand not in self.brands:
                continue
            j = c.idx
            weak, _ = self.sim.weekly_support(j, m[j])
            at = None
            if j in self.opt:
                at = "lower" if m[j] <= self.lo[j] + 1e-3 else "upper" if m[j] >= self.hi[j] - 1e-3 else None
            rows.append(AllocationRow(
                key=c.key, brand=c.brand, media=c.media + (f" @ {self.sim.d.cells[c.cell]}" if c.cell is not None else ""), pot=c.pot,
                current_spend=c.spend, new_spend=c.spend * m[j], change_pct=(m[j] - 1) * 100, multiplier=float(m[j]),
                lower=float(self.lo[j]), upper=float(self.hi[j]), at_bound=at, optimised=j in self.opt, excluded_reason=self.excluded.get(j),
                mroas_new=None if fast else float(self.sim.channel_mroas(m, j).mean()),
                marginal_profit_new=None if fast else float(self.sim.channel_mprofit(m, j).mean()),
                beyond_history=bool(m[j] > c.weekly_cap_mult / 1.2 + 1e-6), weakly_supported=bool(weak and abs(m[j] - 1) > 1e-3)))
        return rows

    def _report(self, m, status, runs, t0, target: float | None = None) -> dict[str, Any]:
        one = np.ones(self.sim.n)
        p0, p1 = self.scope_profit(one), self.scope_profit(m)
        r0, r1 = self.scope_revenue(one), self.scope_revenue(m)
        s0, s1 = self.spend(one), self.spend(m)
        dprof, drev = p1 - p0, r1 - r0
        net = dprof - (s1 - s0)
        outcome: dict[str, Any] = {
            "incremental_revenue": _q(drev), "incremental_profit": _q(dprof), "net_profit_after_spend": _q(net),
            "p_profit_gain": float(np.mean(dprof > 0)), "p_net_gain": float(np.mean(net > 0)),
            "revenue_plan": _q(r1), "revenue_basis": _q(r0),
        }
        checks: list[Check] = []
        warnings: list[str] = []
        if status == "optimal" and runs:
            best = min(r["f"] for r in runs if r["ok"])
            agree = sum(1 for r in runs if r["ok"] and abs(r["f"] - best) <= 0.005 * max(abs(best), 1e-9))
            checks.append(Check(name="Multi-start agreement", status="pass" if agree >= max(2, len(runs) // 2) or len(runs) == 1 else "warn",
                                detail=f"{agree} of {len(runs)} starts reached the best objective (within 0.5%)"))
        viol = [self.sim.channels[j].key for j in self.opt if m[j] < self.lo[j] - 1e-6 or m[j] > self.hi[j] + 1e-6]
        checks.append(Check(name="Channel bounds", status="pass" if not viol else "fail",
                            detail="All channels within bounds" if not viol else "Violated: " + ", ".join(viol)))
        if self.req.mode == ScenarioMode.SIZING:
            proven = np.percentile(net, 5) > 0
        elif self.req.mode == ScenarioMode.CUT:
            proven = True
        else:
            proven = np.percentile(dprof, 5) > 0
        if self.req.mode in (ScenarioMode.REALLOCATE_BRAND, ScenarioMode.PORTFOLIO) and not proven:
            warnings.append("Reallocation not proven: the 90% interval of the profit gain includes zero.")
        if self.excluded:
            warnings.append(f"{len(self.excluded)} weakly measured channel(s) held at last year's level (prior-dominated or borrowed).")
        if target is not None:
            outcome.update({
                "target_revenue": target, "expected_revenue": float(r1.mean()),
                "p_hit_posterior": float(np.mean(r1 >= target)),
                "p_hit_predictive": float(np.mean(self.scope_revenue(m, VERIFY_SEED) >= target)),
            })
        outcome["profit_basis_mean"] = float(p0.mean())
        outcome["profit_plan_mean"] = float(p1.mean())
        outcome["waterfall"] = self._waterfall(m)
        rows = self._rows(m)
        if any(r.beyond_history for r in rows):
            warnings.append("Some channels are planned beyond their historical weekly maximum: the curve there is extrapolated.")
        if any(r.weakly_supported for r in rows):
            warnings.append("Some channels move into a weakly supported part of their response curve (fewer than 4 historical weeks near that level).")
        return {"status": status, "allocation": rows, "outcome": outcome, "checks": checks, "warnings": warnings, "binding": [], "relaxations": [],
                "totals": {"current_spend": s0, "new_spend": s1, "spend_change": s1 - s0, "spend_change_pct": (s1 / s0 - 1) * 100 if s0 else 0.0,
                           "brands": self.brands, "optimised_channels": len(self.opt)},
                "runtime_s": round(time.time() - t0, 2), "headline": self._headline(status, outcome, s0, s1, proven)}

    def _waterfall(self, m: np.ndarray) -> list[dict[str, Any]]:
        """Profit change attributed to each channel move, applied one at a time from the largest spend change down.
        Sequential attribution: the steps add up exactly to the total expected profit change."""
        one = np.ones(self.sim.n)
        moved = [j for j in range(self.sim.n) if abs(m[j] - 1) > 1e-6 and self.sim.channels[j].brand in self.brands]
        moved.sort(key=lambda j: -abs((m[j] - 1) * self.sim.spend0[j]))
        cur, prev = one.copy(), float(self.scope_profit(one).mean())
        out = []
        for j in moved:
            cur[j] = m[j]
            now = float(self.scope_profit(cur).mean())
            out.append({"key": self.sim.channels[j].key, "spend_change": float((m[j] - 1) * self.sim.spend0[j]), "profit_change": now - prev})
            prev = now
        return out

    def _headline(self, status, o, s0, s1, proven) -> str:
        mode = self.req.mode
        dp = o["incremental_profit"]
        if mode == ScenarioMode.GOAL_SEEK:
            kind = "on average" if self.req.target_kind == "expected" else f"with P(hit) >= {self.req.target_probability:.0%}"
            return (f"{_cr(s1)} reaches +{self.req.target_growth_pct:.1f}% revenue {kind} ({(s1 / s0 - 1) * 100:+.1f}% vs last year's "
                    f"quarter spend); predictive P(hit) = {_pct(o['p_hit_predictive'])}")
        if mode == ScenarioMode.SIZING:
            n = o["net_profit_after_spend"]
            return f"Spend {_cr(s1)} ({(s1 / s0 - 1) * 100:+.1f}%): net profit after spend {_cr(n['mean'])} (90% interval {_cr(n['p05'])} to {_cr(n['p95'])})"
        if mode == ScenarioMode.CUT:
            return (f"Cutting to {_cr(s1)} ({(s1 / s0 - 1) * 100:+.1f}%) changes contribution profit by {dp['mean'] / 1e7:+,.2f} Cr "
                    f"(90% interval {dp['p05'] / 1e7:+,.2f} to {dp['p95'] / 1e7:+,.2f} Cr); spend saved {_cr(s0 - s1)}")
        if mode == ScenarioMode.WHAT_IF:
            return f"Plan spend {_cr(s1)}: contribution profit {dp['mean'] / 1e7:+,.2f} Cr vs last year's plan (P(gain) = {_pct(o['p_profit_gain'])})"
        tag = "" if proven else " Not proven: the interval includes zero."
        if abs(s1 / s0 - 1) > 0.005:  # the total budget changed: profit must be read net of the extra (or saved) spend
            n = o["net_profit_after_spend"]
            return (f"Budget {(s1 / s0 - 1) * 100:+.1f}% ({_cr(s1)}): contribution profit {dp['mean'] / 1e7:+,.2f} Cr (90% interval "
                    f"{dp['p05'] / 1e7:+,.2f} to {dp['p95'] / 1e7:+,.2f} Cr); net of the spend change {n['mean'] / 1e7:+,.2f} Cr "
                    f"(90% interval {n['p05'] / 1e7:+,.2f} to {n['p95'] / 1e7:+,.2f} Cr), P(net gain) = {_pct(o['p_net_gain'])}.")
        return (f"Same budget, better mix: {dp['mean'] / 1e7:+,.2f} Cr contribution profit (90% interval {dp['p05'] / 1e7:+,.2f} to "
                f"{dp['p95'] / 1e7:+,.2f} Cr), P(gain) = {_pct(o['p_profit_gain'])}.{tag}")
