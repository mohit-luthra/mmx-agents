# mmx-agents: Demo Build Scope (v2.5)

> **Alignment rule (non-negotiable):** the demo presents the **full design in DESIGN_DOC.md**. This file never simplifies a design component; it only adds (a) how each one is delivered and (b) a tested fallback *underneath* it. A fallback is shown only if the champion fails, and the screen says so. If anything here seems to conflict with the design doc, the design doc's version is what gets built and presented.

**Principle: full sophistication where it's computed in advance, engineered robustness where it runs live.**
Heavy statistics run offline the night before, so they carry no live-demo risk and keep full depth. The live layer (UI, agents, LLM, optimizer) is built for zero failures.
`DESIGN_DOC.md` is the specification; this file is the delivery plan. The champion (design-doc version) is presented unless it fails its tests; if a fallback is shown, **the talk track says so**: "this is the fallback; here's why the champion wasn't used; here's what it would have shown."

---

## 0. Authenticity: the agents must be provably live

**The risk:** if the interviewer reads the code and finds agent outputs that were recorded in advance and replayed, the demo looks fake, which is worse than a crash.

**The line:**
- **Cached computation is legitimate:** full MCMC fits and Shapley are saved with provenance (timestamp, data hash, sampler log). Every MMM practitioner does this.
- **Cached agent behaviour is not allowed:** no recorded transcripts, no pre-written answers, no scripted decisions. Agents always run live.

**How we make "live" verifiable, not just claimed:**

| Proof | How |
|---|---|
| **Fresh data, generated live** | The demo starts by generating a new synthetic dataset with a seed the interviewer picks. Planted issues change type, position and size with the seed. Generation takes seconds. Nothing downstream can have been prepared for this exact data |
| **Interviewer injects a problem** | The interviewer edits a file live from an announced menu (column rename, deleted weeks, spend × 100,000, duplicate row) or anything else they like. The Data Agent has to handle something it has never seen. Each menu item is rehearsed on **both** paths: auto-fix (Tier 1, with proof) and escalation (Tier 2 / blocked), so either outcome is a demonstrated behaviour |
| **Visible LLM call log** | A live panel shows every LLM call: payload, response, latency, tokens, and the tool chosen. **Redaction follows the design doc's context-object policy:** brand names pseudonymised (Brand_A) and no data rows ever sent, so there's nothing to hide; the schema, issue list, tool name, arguments and response are shown in full. The interviewer watches decisions happen |
| **Source badge on every result** | Every API response carries `source: live / cache / fallback`, shown as a badge in the UI. Nothing cached is ever presented as live |
| **Replay cache off by default** | With Groq working, every call is live. The replay cache is used **only** when the circuit breaker trips, and then the badge says REPLAY |
| **Real fit, kicked off at minute 0** | Right after the fresh data is generated, the **full champion model** (same spec as the design doc, nothing simplified) starts fitting in the background on that data. Meanwhile the demo shows last night's fit, labelled with its own data hash. **Timing rule:** the draw count is set from a measured run on the demo laptop so the expected time is < 15 min (2× margin inside a 30-min window). Only the number of draws is reduced, never the model. If even that can't fit, the live fit is presented honestly as "started on your data, completes after the call; here's last night's run on the same spec" |
| **Live quick fits** | The Model Agent's candidate refits and the calibration refit run live as quick fits on one brand (timed < 2 min). Pre-fitted versions exist only as labelled fallbacks |
| **Open code, clear paths** | Cache code lives in one module (`artifacts/`), used only by the fallback path; the repo README explains it. Evaluation results across 10+ seeds show the agents generalise, so they can't have been memorised for one dataset |

**What stays deterministic is also stated openly:** validators, fix codes, the model, ROI and the optimizer are deterministic **by design**. The agent decides which tool to use and why; the tool does the work. That's the architecture, not a shortcut, and the UI labels each step as `agent decision` or `deterministic tool`.

---

## 1. Stack (same as Echo)

| Layer | Choice |
|---|---|
| Frontend | React 18 + Vite + TypeScript + Zustand (Echo shell, stage rail, AgentPanel, dashboard patterns reused) |
| Backend | FastAPI, Pydantic v2 contracts as the single source of truth |
| Types | TypeScript types **generated** from Pydantic (no hand-copied types → no drift) |
| Live updates | SSE for agent transcript and job progress |
| Model | PyMC + nutpie, hierarchical (full design) |
| Jobs | Training/decomposition in a separate process with timeout + memory cap |
| LLM | Groq behind the provider gateway |

**Why React + FastAPI rather than a simpler UI (e.g. Streamlit):** the Echo shell (stage rail, AgentPanel, dashboard patterns) is reused, so the extra cost is low; the demo shows the production architecture; and Pydantic-generated types remove the frontend/backend drift that is the usual argument for a single-process UI.

**Reused from Echo:** frontend shell and components, error-code pattern, run store, fix-code vocabulary, profiler, bundle/publish pattern. **Not reused:** Meridian engine (different model).
**Built new for this case study** (the "what's actually new" answer): hierarchical PyMC engine, mixture likelihood, Shapley decomposition, ROI/optimizer/goal-seek, the four agent loops, numeric-grounding and claim-type verifiers, calibration flow, platform reconciliation view, synthetic data generator with sealed truth.

---

## 2. Every sophisticated component ships with a tested fallback

The champion version is what we present. The fallback is built and tested too, and the system switches automatically if the champion fails, saying so on screen.

| Component | Champion (presented) | Automatic fallback | Runs |
|---|---|---|---|
| Model | Full hierarchical: cross-brand pooling, brand-level media + cell deviations, Gaussian-mixture likelihood with cross-cell correlation | Per-brand model, Gaussian errors (fitted the same night; used if the champion fails the scorecard) | Offline |
| Brand E | Sequential prior from D, labelled "borrowed" | Same | Offline |
| Decomposition | Shapley on original scale, 14 groups, permutation-sampled, exact-validated | Per-channel on/off counterfactual (always computed anyway for ROAS) | Offline |
| ROI | Full §10: ROAS, mROAS, profit return with channel margins, cohort vs window; cohort ROAS shown with the caveat "conditional on prior media history; cohorts don't add up" | — | Offline, cached |
| Optimizer | SLSQP on expected profit, multi-start, all constraints incl. weekly caps and pots; CVaR option; infeasibility named | Same without CVaR | **Live** (budgeted < 30 s within-brand, < 2 min portfolio) |
| Goal-seek | Expected-target + probability-target = true minimum-spend (design §19.14, sigmoid approximation); if P(hit) is non-monotonic in scale, grid over scale with shape re-optimised per point, reporting the **minimum** feasible scale; **no feasible scale → `infeasible` naming the binding constraints** (never a search-bound number) | Bisection on scale | **Live** |
| Insights | Tool routing + numeric gate + claim-type verifier | Question menu (LLM off) | **Live** |
| Data Agent | Full loop | Manual mode, same tools | **Live** |
| Model Agent | Diagnose → propose → **live quick refit** (same model spec as the champion, fewer draws, one brand) + full calibration protocol | Fixed candidate sequence; pre-fitted candidates only if the quick fit misses its time budget (badge = FALLBACK) | **Live** |

**Model run selector (in the Model stage UI): the user chooses, visibly**

| Option | What it does | Shown |
|---|---|---|
| **Run live: full** | Fits the champion model on the current dataset (all draws) as a background job | Progress, ETA; badge LIVE when done |
| **Run live: quick** | Same model spec, fewer draws; for iteration | Badge LIVE · PRELIMINARY (can't certify ROI) |
| **Load saved model** | Loads a previously fitted model version | **Provenance card**: run ID, timestamp, model spec hash, data hash, chains/draws, sampler time, R-hat/ESS/divergences, scorecard result |

Rules:
- **Data-hash check:** a saved model whose data hash differs from the current dataset is shown with a clear warning ("fitted on a different dataset, seed X"), and its numbers are labelled as such. It is never presented as a fit of the current data.
- **Spec check:** a saved model whose spec hash differs from the current champion spec is labelled "older spec".
- Every result view carries the run ID and badge of the model it came from.
- Talk track: "Full MCMC takes ~N minutes on this laptop, so the platform keeps versioned fits. You can run live or load a saved version; either way you see exactly which run produced the numbers." (N = measured.)

**Two kinds of switch, never silent:**
- **Pre-demo (normal case):** champion vs fallback is decided by the scorecard on the night-before build and recorded in the run manifest. The demo loads whichever passed.
- **Runtime (rare):** triggers only on cache/hash mismatch or a job failure. The UI shows a "showing fallback model: <reason>" banner, and the **whole session** switches (Insights and Scenarios included), so numbers from two models are never mixed in one answer.

**Rule:** a feature is "in" only when both its champion and its fallback pass their tests. Anything that can't reach that by the deadline moves to "designed, not built" in the deck. It isn't demoed half-working.

---

## 3. Live-layer engineering (where failures actually happen)

| Risk | Safeguard |
|---|---|
| Frontend crash | `ErrorBoundary` per stage/panel; every API call through one typed client that converts errors into a status card, never a blank screen |
| Backend error | Global handler returns structured `{code, message, fix}`; every route returns `ok / warn / blocked` |
| Schema drift | Types generated from Pydantic in the build; a type check fails the build |
| Slow call | Every live call has a timeout and a cached result to show instead |
| LLM failure | Replay cache → retry with backoff → circuit breaker → deterministic mode banner |
| Wrong state | Atomic state writes, per-run lock, state stored after every step (resume, never restart) |
| Demo drift | **Demo mode**: a fixed run ID with all artifacts pinned and hashed; preflight verifies them. **Hash mismatch → "stale" banner on that view, not a hard stop**; presenter says "this is from last night's run" and continues |
| Background fit running | Progress indicator + ETA + "showing last night's fit, hash <X>" banner; badge switches CACHE → LIVE when it lands. If it fails or times out: "the live fit hit its limit; here's last night's fit, same spec, hash <X>" |
| Untested path | **Playwright end-to-end test** of the live-moment sequence (Data Agent loop → Tier 2 approval → calibration → Insights → Scenarios → LLM-off), not the deck. Runs in CI on every change and once on the demo laptop in preflight; must pass 3× in a row in CI. If it's flaky **on the demo laptop only**, the manual rehearsal (every live moment run 3×) is the fallback gate — the test must not become a new single point of failure |

---

## 4. What runs live, and the switch-over

| Live moment | If it fails |
|---|---|
| Fresh-seed files (+ interviewer's injected issue) → Data Agent → clean panel | Manual mode (same tools, human-driven). **No recorded transcript exists** |
| Tier 2 approvals (lakhs, umbrella) | Manual mode |
| Calibration (awareness declined, ROAS accepted) → live quick refit | Pre-fitted calibrated model loads, badge = FALLBACK |
| Insights questions, **live, including the interviewer's own** | Replay cache (badge = REPLAY) → question menu |
| Comparative claim caught (P = 0.62) | Cached answer |
| Scenarios: extra ₹5 Cr; +10% target, both modes | Deterministic; cached result if over time budget |
| Groq removed mid-demo | Shown on purpose: banner, work continues |

**Background fit is live, not foreground:** it starts at minute 0 on the fresh data; when it lands, the views switch from badge CACHE to LIVE. **Never live in the foreground:** full fits and Shapley (they run in the background from minute 0, and last night's versions are shown until they finish, labelled). **Synthetic data generation is live**, with the interviewer's seed.

---

## 5. Build order (each step leaves a working demo)

| Step | Deliverable | Working demo after |
|---|---|---|
| 1 | Synthetic generator + sealed truth + planted issues | Data story |
| 2 | Pydantic contracts, three fact tables, validators, fix codes, run store | Data pipeline (API) |
| 3 | React shell from Echo + Data stage UI in Manual mode | **Data demo, no LLM** |
| 4 | PyMC hierarchical champion + per-brand fallback, offline, cached; scorecard | Model results |
| 5 | Shapley, ROI, response curves, optimizer, goal-seek, results bundle + Results/Scenario UI | **Full deterministic demo** |
| 6 | LLM gateway + Data Agent (transcript, approvals inbox) | Agent demo #1 |
| 7 | Insights (+ verifiers) + Scenario Agents | Agent demo #2 |
| 8 | Model Agent + calibration flow | Full demo |
| 9 | Adoption views (reconciliation card, change log, labels), deck, Playwright, rehearsal ×3, backup video | Ready |

**Playwright grows with the demo:** smoke test at Step 3 (Data stage loads, Manual repair works), extended at Step 5 (deterministic demo), Step 7 (agent loops), full live-moment sequence at Step 9, so "runs in CI on every change" is true from the first working demo.

---

## 6. Gates before a step is "done"

- One command starts backend + frontend from a fresh clone.
- Playwright demo script passes 3× consecutively.
- Each live moment's fallback has been triggered on purpose once.
- **Recovery gates, per mode:** matched-mode data (DGP = champion's functional forms) → parameter + ROAS recovery within a stated band; stress-mode data (Weibull, interactions, confounding) → business-level recovery reported, labelled as such. The demo states which mode its sealed-truth numbers come from.
- **Night-before build < 2 hours wall-clock** (all fits + Shapley + ROI + bundle), so a late code change can still regenerate every cached artifact.
- Runtime budgets met (quick fit < 2 min, Shapley < 10 min offline, optimizer < 30 s / < 2 min).
- No uncaught exception reaches the screen.

---

## 7. Night-before / day-of checklist

- [ ] Fresh clone → install from lockfiles (`uv`/pip-tools + `package-lock.json`) → `make demo` works
- [ ] Demo-mode artifacts present, hashes match (preflight green)
- [ ] Replay cache filled from the final rehearsal (fallback only; off by default)
- [ ] Manual mode rehearsed once as the Data Agent's only fallback (there is no recorded transcript)
- [ ] Decide in advance the minute-mark at which you stop waiting for the background fit and say the CACHE line
- [ ] Rehearse with **3 unseen seeds** and **3 unrehearsed injected problems**, so the agent is never only tested on familiar data
- [ ] Groq key valid; LLM-off path tested
- [ ] Playwright green ×3
- [ ] Backup video recorded
- [ ] **Rehearsal order:** (1) Groq killed → deterministic mode (shown on stage, so rehearsed); (2) Data Agent live loop, including seeing the 3-iteration cap escalate once so it isn't mistaken for a failure; (3) all rehearsed Insights questions hit the replay cache; (4) runtime fallback switch seen once. Other fallbacks: tested, not rehearsed on stage
- [ ] Laptop: power plugged in, notifications off, other apps closed

---

## 8. Alignment map: design doc → demo (champion is always the design version)

| Design doc | Presented in the demo as | Delivered |
|---|---|---|
| §4–6 Four bounded agent loops, Tier 0/1/2, approval tokens, "what agents can't do" | As designed | Live |
| §7 Data contract, edge cases, three fact tables (§19.10) | As designed | Live |
| §8 Synthetic data: 5 brands × 4 channels, ATL/BTL/digital/retail, planted issues, sealed truth, matched + stress modes | As designed; **generated live from the interviewer's seed** | Live |
| §9 Hierarchical model: pooling, brand-level media + cell deviations, mixture likelihood, cross-cell correlation, exposure vs spend, Brand E sequential prior | As designed | Full fit: night before + background live; quick refits live |
| §9.4a Calibration protocol with estimand checks | As designed | Live |
| §9.5 Three-layer evaluation; §9.7 scorecard | As designed | Offline + shown |
| §9.8 Shapley (original scale, reference levels) | As designed | Offline |
| §10 ROAS / profit return / marginal / cohort vs window / channel margins | As designed | Offline, shown live |
| §11 + §19.14/19.21 Optimizer and goal-seek (profit objective, CVaR, constraints, chance-constrained) | As designed | Live |
| §13 LLM gateway, privacy, circuit breaker | As designed | Live |
| §19.19 Claim-type verifier | As designed | Live |
| §20 Adoption: reconciliation view, decision labels, change log, geo-test loop | As designed | Live views |
| Meridian adapter | Future in both documents | — |
