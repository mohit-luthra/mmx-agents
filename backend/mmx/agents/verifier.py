"""Deterministic answer gates for the Insights and Scenario Agents (design 4, 19.19).

1. Numeric grounding: every number in the answer must appear in that turn's tool outputs (in any of the
   usual renderings: raw, rounded, percent, crore, lakh), or in the user's question.
2. Claim types: a claim needs its statistic in the tool output.
   - comparative  -> P(X > Y) (or a ranking P); if 0.2 < P < 0.8 the answer must say "not distinguishable"
   - profitability -> P(profit return > 1)
   - trend / change -> Shapley contribution change between the two periods
   - recommendation -> an optimizer / scenario result, never a single ROAS figure
"""

from __future__ import annotations

import re
from typing import Any, Iterable

NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d[\d,]*(?:\.\d+)?")

CLAIM_PATTERNS = {
    "comparative": re.compile(r"\b(better|worse|higher|lower|outperform\w*|beats?|best|worst|top|stronger|weaker|more efficient|less efficient|ranks?|ranked|than)\b", re.I),
    "profitability": re.compile(r"\b(profitable|unprofitable|makes? money|loses? money|losing money|pays? back|pay for itself|break ?even)\b", re.I),
    "trend": re.compile(r"\b(dropped|fell|declined|decreased|increased|rose|grew|growth in|because of|drove|driven by|due to)\b", re.I),
    "recommendation": re.compile(r"\b(move|shift|reallocat\w*|should (spend|invest|cut|increase|reduce)|invest more|cut (the )?budget|increase (the )?(budget|spend))\b", re.I),
}
NOT_DIST = re.compile(r"not (statistically )?distinguishable|can(not|'t) (be )?distinguish|indistinguishable|too close to call", re.I)


def _walk(o: Any) -> Iterable[Any]:
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _walk(v)
    else:
        yield o


def allowed_numbers(outputs: list[dict[str, Any]], extra_text: str = "") -> set[float]:
    """Every number in the tool outputs, in the renderings an answer may use: raw, x100 (percent), /100,
    crore (/1e7), lakh (/1e5), million (/1e6). Not pre-rounded: matching rounds to the answer's own precision."""
    vals: set[float] = set()

    def add(x: float) -> None:
        for v in (x, x * 100, x / 100, x / 1e7, x / 1e5, x / 1e6):
            vals.add(abs(v))

    for o in outputs:
        for v in _walk(o):
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                add(float(v))
            elif isinstance(v, str):
                for m in NUM_RE.findall(v):
                    try:
                        add(float(m.replace(",", "")))
                    except ValueError:
                        pass
    for m in NUM_RE.findall(extra_text):
        try:
            add(float(m.replace(",", "")))
        except ValueError:
            pass
    return vals


def _grounded(token: str, allowed: set[float]) -> bool:
    """A written number is grounded if some allowed value, rounded to the number of decimals written, equals it."""
    t = token.replace(",", "").lstrip("+-")
    x = abs(float(t))
    nd = len(t.split(".")[1]) if "." in t else 0
    return any(round(a, nd) == x for a in allowed)


RULE_CONTEXT = re.compile(r"(P\s*\([^)]*\)\s*(=|≥|≤|>=|<=|>|<|of|is)\s*|[=≥≤<>]\s*|\b(above|below|exceeds?|at least|at most|greater than|less than|over|under)\s+)$", re.I)
INTERVAL_LEVELS = {90.0}  # every interval the tools report is 90% (p05 to p95); '95% CI' is a mislabel and must fail


RULE_CONSTANTS = {1.0, 0.8, 0.2}  # breakeven and decision-label thresholds: fixed by the method, valid in any answer


def numeric_grounding(answer: str, outputs: list[dict[str, Any]], question: str = "") -> tuple[bool, list[str]]:
    allowed = allowed_numbers(outputs, question) | RULE_CONSTANTS
    bad = []
    for mt in NUM_RE.finditer(answer):
        m = mt.group(0)
        try:
            x = float(m.replace(",", ""))
        except ValueError:
            continue
        if 1990 <= abs(x) <= 2100 and float(x).is_integer():
            continue  # years and quarter labels
        if float(x).is_integer() and abs(x) <= 10 and not RULE_CONTEXT.search(answer[max(0, mt.start() - 24): mt.start()]):
            continue  # counts, 'N in 10' labels, quarter numbers; never inside a probability or threshold rule
        if abs(x) in INTERVAL_LEVELS and answer[mt.end(): mt.end() + 1] == "%":
            continue  # "90% interval"
        if not _grounded(m, allowed):
            bad.append(m)
    return not bad, bad


def claim_types(answer: str) -> list[str]:
    return [k for k, rx in CLAIM_PATTERNS.items() if rx.search(answer)]


def check_claims(answer: str, tool_results: list[dict[str, Any]]) -> tuple[bool, list[str], list[str]]:
    """Returns (ok, failures, claim types found)."""
    kinds = claim_types(answer)
    names = {t["tool"] for t in tool_results}
    stats = [t.get("output", {}).get("stats", {}) for t in tool_results]
    fails = []
    if "comparative" in kinds:
        ps = [s.get("p_a_beats_b") for s in stats if "p_a_beats_b" in s] + [s.get("p_top_beats_second") for s in stats if "p_top_beats_second" in s]
        ps = [p for p in ps if p is not None]
        if not ps and not names & {"scenario"}:
            fails.append("Comparative claim without P(X > Y) in the tool output")
        elif any(0.2 < p < 0.8 for p in ps) and not NOT_DIST.search(answer):
            fails.append("P(X > Y) is between 0.2 and 0.8: the answer must say the channels are not distinguishable")
    if "profitability" in kinds:
        has = any("p_profit_return_above_1" in s for s in stats) or any("p_profitable" in str(t.get("output", {}).get("table", ""))
                                                                       for t in tool_results)
        if not has and "scenario" not in names:
            fails.append("Profitability claim without P(profit return > 1) in the tool output")
    if "trend" in kinds and "contribution_change" not in names and "scenario" not in names:
        fails.append("Trend / causal-change claim without a Shapley contribution change between the two periods")
    if "recommendation" in kinds and "scenario" not in names:
        fails.append("Budget recommendation without an optimizer or scenario result")
    return not fails, fails, kinds


# ---------------------------------------------------------------- meaning gates
CITE = re.compile(r"\[kb:([a-z0-9-]+)\]")
PROB_CLAIM = re.compile(r"P\s*\(([^()]*)\)\s*(?:=|is|of|≈|~)\s*(\d*\.?\d+)\s*(%?)", re.I)
SIGNED_CHANGE = re.compile(r"\b(fell|dropped|declined|decreased|rose|grew|increased|went (?:up|down))\s+(?:by\s+)?(?:a\s+predicted\s+|an?\s+|about\s+)?[-−‑–+]\s*₹?\d", re.I)
TYPE_WORDS = {"digital": "DIGITAL", "atl": "ATL", "btl": "BTL", "retail media": "RETAIL", "retail": "RETAIL"}
TYPE_SPAN = re.compile(r"\b(digital|atl|btl|retail media|retail)\b(?:[^.;:]|\.(?=\d)){0,40}?\b(?:from|including|such as|like|channels?|media|cuts?|:)\s+((?:[^.;]|\.(?=\d)){0,160})", re.I)


def citation_gate(answer: str, returned: list[str], required: bool) -> tuple[bool, str]:
    """Concept answers must cite knowledge sections; every citation must be a section that was returned this turn."""
    cited = CITE.findall(answer)
    bad = [c for c in cited if c not in returned]
    if bad:
        return False, "Cited sections that were not retrieved: " + ", ".join(sorted(set(bad)))
    if required and not cited:
        return False, "A concept answer must cite the knowledge sections it uses, e.g. [kb:" + (returned[0] if returned else "id") + "]"
    return True, ("Cites " + ", ".join(sorted(set(cited)))) if cited else "No citations needed"


def _probabilities(outputs: list[dict[str, Any]]) -> set[float]:
    vals: set[float] = set()

    def walk(o: Any, key: str = "") -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, k)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v, key)
        elif isinstance(o, (int, float)) and not isinstance(o, bool) and (key.startswith("p_") or key.startswith("p_hit") or key == "p_profitable"):
            vals.add(float(o))
    for o in outputs:
        walk(o)
    return vals


def threshold_gate(answer: str, outputs: list[dict[str, Any]], kb_numbers: set[float]) -> tuple[bool, str]:
    """A stated probability, e.g. 'P(profit return > 1) = 0.99', must equal a probability in the tool output or a rule
    threshold in the cited knowledge (0.8, 0.2). Stops invented rules such as 'only when P(...) = 1'."""
    allowed = _probabilities(outputs) | {0.8, 0.2} | {v for v in kb_numbers if 0 < v < 1}
    bad = []
    for m in PROB_CLAIM.finditer(answer):
        raw, pct = m.group(2), m.group(3)
        try:
            v = float(raw) / (100 if pct else 1)
        except ValueError:
            continue
        nd = len(raw.split(".")[1]) if "." in raw else 0
        nd = nd + 2 if pct else nd
        if v in (0.0, 1.0) and nd == 0:
            ok = any(abs(a - v) < 1e-9 for a in allowed)  # certainty ("= 1", "= 0") must be exact, not 0.99 rounded
        else:
            ok = any(round(a, nd) == round(v, nd) for a in allowed)
        if not ok:
            bad.append(m.group(0))
    return (not bad), ("Probabilities match the tool output or the stated rule" if not bad else "Probability not in the tool output or the rule: " + "; ".join(bad[:3]))


def wording_gate(answer: str) -> tuple[bool, str]:
    """'fell by -0.98 Cr' reads as a double negative: write the size without a sign after fell / rose."""
    m = SIGNED_CHANGE.search(answer)
    return (m is None), ("Changes worded plainly" if m is None else f"Write the size without a sign after the verb: '{m.group(0)}'")


def type_gate(answer: str, media_types: dict[str, str]) -> tuple[bool, str]:
    """A media named under a type word must have that type (e.g. TV is ATL, not digital)."""
    bad = []
    for m in TYPE_SPAN.finditer(answer):
        want = TYPE_WORDS[m.group(1).lower()]
        for media, typ in media_types.items():
            if re.search(r"\b" + re.escape(media) + r"\b", m.group(2), re.I) and typ != want:
                bad.append(f"{media} is {typ}, not {want}")
    return (not bad), ("Media types match the tool output" if not bad else "; ".join(sorted(set(bad))[:3]))
