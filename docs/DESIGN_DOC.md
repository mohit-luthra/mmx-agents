# mmx-agents — Design Doc (v1.5.2 — architecture frozen; §19 implementation notes, §20 adoption; ATL/BTL/TTL coverage)

> **v1.4.2 errata (design closed after this — further changes come from test results only):** budget-sizing breakeven uses 1/CM^eff,marginal (§11) · Shapley on the original KPI scale, revenue wraps volume × price (§9.8) · P(hit) defined; posterior-predictive is the business default (§11) · two carryover metrics: window contribution vs investment-cohort ROAS (§10) · channel weights s_bc frozen from a pre-declared reference period (§9.2) · reproducibility + ground-truth consistency + parameter vs business recovery (§14).

> **v1.4.1 implementation corrections (no architecture change):** exact mixture expectation, component by component (§9.2) · explicit volume → revenue conversion in ROAS (§10) · effective margin weighted by incremental revenue, with a separate marginal version (§10) · Shapley reference levels per driver (§9.8) · quick fits screen only, full fits certify (§9.6) · goal-seek in expected-target and probability-target modes (§11) · sealed truth stores national-media contribution by cell, not cell ROAS (§8.5).

> **v1.4 changes (last design revision; everything after this is implementation):** Gaussian-mixture errors on log sales instead of Student-t, so expected revenue is finite (§9.2) · Shapley reconciles to the model prediction, residual shown separately, runtime to be benchmarked (§9.8) · national-media ROAS reported at brand level only; cell level gets contribution share (§10, §12) · monetary net price required for revenue from a volume model (§7.1, §9.2) · cell multipliers normalised to a sales-weighted mean of 1 (§9.2) · lagged-sales control removed from the endogeneity table (§9.4) · contribution margin by brand × channel with brand GM fallback (§10, §11) · approval tokens bound to run, dataset version, user and expiry (§6).

> **v1.3 changes (scope frozen after this):** exposure vs spend separated (§9.2, §11) · three-layer evaluation to stop holdout overfitting (§9.5) · stricter auto-repair: unit fix needs corroboration, key duplicates go to Tier 2 (§6, §7.2) · volume preferred KPI; price-sign check depends on KPI (§7.1, §9.7) · order-independent (Shapley) decomposition (§9.8) · cell deviations zero-sum; shared brand-week shock replaced by cross-cell correlated errors (§9.2) · weekly no-extrapolation rule + support flags (§11) · Meridian marked future-only (§3, §9.6).

> **v1.2 changes:** national media modelled at brand level with pooled cell deviations + shared brand-week shock (§9.1–9.2) · category level not estimated; D↔E cannibalisation is a labelled misspecification test (§8, §9.2) · ROAS / profit return / marginal naming with correct breakevens (1/GM) (§10) · optimizer maximises profit, CVaR option, multi-start (§11) · calibration protocol with estimand checks (§9.4a) · Tier 2 approvals bound to a parameter hash with before/after preview (§6) · LLM egress policy (§13) · richer evaluation metrics, 4-scenario demo, 5 screens, phased build with completion criteria, PyMC only (§14–16).

> **v1.1 changes:** duplicate-handling wording unified (§6, §7.2) · scenario simulation assumptions + curve scope defined (§11) · optimizer objective made smooth; quantiles evaluated post-hoc (§11) · runtime state vs exported files standardised (§3, §12) · Scenario Agent placement in UI/demo (§4, §15) · baseline-share caveat (§9.7).

**Agentic Media ROI / MMX system for a multi-brand consumer goods company**
Single source of truth. Supersedes all earlier brainstorm rounds. If code disagrees with this doc, fix one of them deliberately — never silently.

---

## 0. The one-paragraph pitch

**Headline claim:** agents cut dataset preparation, model iteration and time-to-answer (numbers from the evaluation harness, §20.7), while every client-facing number stays deterministic and auditable — and the faster cycle is what lets marketers refresh and actually use the model (§20). Agents accelerate the analyst; they don't replace the model.


Most "AI for MMM" demos wrap a chatbot around a model. This system does the opposite: a **deterministic, auditable MMX core** (data contract → repair recipe → hierarchical Bayesian model → ROI → optimizer → portable JSON) that humans can run end-to-end by hand, with **agents layered on top** that run closed loops — observe, plan, act through typed tools, verify deterministically, escalate. Agents make the analyst faster; they never become a single point of failure, never touch raw data, and never produce a number the client sees.

---

## 1. What is being evaluated → what we show

| Their ask | What "good" looks like | Owner |
|---|---|---|
| 1. Reduce time to analytical dataset | Messy multi-brand files → model-ready panel in minutes, with an audit trail | **Data Agent** |
| 2. Reduce time to final model + iterate on business intuition | Fewer fit→diagnose→refit cycles; "our lift test says YouTube ≈ 2×" becomes a calibrated prior and a refit | **Model Agent** |
| 3. Faster insights for users | Plain-English questions → grounded, correct answers + scenario planning | **Insights Agent + Scenario Agent** |
| "Development **and adoption**" (the brief's framing) | Marketers trust, understand and use the numbers in real planning | **§20 Adoption** |
| Synthetic data + prototype | 4+1 brands × 4 sales channels, planted problems, sealed ground truth | `synth/` |
| Methodology depth | Hierarchy, ROI, optimizer, endogeneity, promo/trade economics | §9–§11 |
| Agentic vs deterministic | Explicit map across the full MMX cycle | §5 |

**Upgrade over Echo (say this openly):** Echo's LLM touchpoints are *LLM-assisted* — one suggestion, then stop. Here agents run *loops* with stop rules and escalation. Echo is single-brand national; this is multi-brand × sales-channel hierarchical. Echo's deterministic pieces (fix codes, profiler, bundle contract, engine abstraction) are reused.

---

## 2. Design principles

1. **LLM decides *what*; code does *how*.** All data changes, math, checks and numbers are deterministic Python.
2. **Tools are the product; the agent is one caller.** Agents and humans call the *same* typed tool functions. Manual mode is not a backup path — it is the same path.
3. **Raw data is immutable.** Every change is a step in a replayable fix-code recipe applied to a working copy. Nothing is deleted; exclusions are flag columns + filters, always listed.
4. **Fail safe, never fail loud.** No crash, no red screen. Every stage returns `ok / warn / blocked` with a reason and a next step.
5. **Minimum data to the LLM.** Schema, aliased names, summary stats, flags. Never rows. Every payload logged.
6. **Simplicity.** JSON state files as source of truth, small typed tools, one state machine. No framework that hides control flow.

---

## 3. Architecture

```
            ┌──────────────────────── UI (React) ────────────────────────┐
            │ Pipeline view │ Agent transcript │ Approval inbox │ Chat │ Scenario planner │
            └──────────────────────────────┬──────────────────────────────┘
                                           │ REST + SSE
            ┌──────────────────────── API (FastAPI) ─────────────────────┐
            │  Supervisor (stage state machine, mode per stage: Auto/Assist/Manual)  │
            │      │             │              │               │                │
            │  Data Agent   Model Agent   Insights Agent   Scenario Agent       │
            │      └─────────────┴──────┬───────┴───────────────┘                │
            │                    LLM Gateway (cache, limits, fallback, audit)     │
            │                           │                                         │
            │               TOOL REGISTRY (typed Pydantic in/out)                 │
            └───────────────────────────┬─────────────────────────────────────────┘
                                        │
   ┌──────────────────── DETERMINISTIC CORE (pure Python) ─────────────────────┐
   │ contracts · profiler · validators · fix executor · granularity · features │
   │ PyMC hierarchical engine (nutpie) · ROI engine (Meridian = future)        │
   │ optimizer · scenario engine · bundle writer                                │
   └───────────────────────────────────────────────────────────────────────────┘
   Runtime state (internal): state/<run_id>/run_state.json · actions.jsonl · llm_audit.jsonl
   Exports (deliverables):   artifacts/runs/<run_id>/export/*.json  (see §12)
```

**Two kinds of files, never mixed:**
- **Runtime state** (`state/<run_id>/`) — what the system needs to resume: `run_state.json` (source of truth for stage status, recipe, approvals), `actions.jsonl` (append-only action + undo log), `llm_audit.jsonl` (every LLM payload/response), `llm_cache/`.
- **Exports** (`artifacts/runs/<run_id>/export/`) — what humans and other dashboards consume (§12). Generated from runtime state by `bundle.py`; `audit_log.jsonl` there is the merge of `actions.jsonl` + `llm_audit.jsonl` with client identifiers stripped.
- **Golden artifacts** (`artifacts/golden/`) — pre-computed champion `posterior.nc` + its export folder, used by Cached mode.

### Repo

```
mmx-agents/
├── docs/DESIGN_DOC.md
├── synth/      generate_cpg_data.py · dgp.py · sealed_truth.json · eval_harness.py · golden_questions.yaml
├── core/       contracts.py · profiler.py · validators.py · fix_codes.py · fix_executor.py
│               granularity.py · features.py · engines/{base.py, pymc_hier.py}   (meridian_adapter.py = future, not MVP)
│               diagnostics.py · roi.py · optimizer.py · scenario.py · bundle.py
├── tools/      registry.py  (the ONLY surface agents can call)
├── agents/     llm_gateway.py · supervisor.py · data_agent.py · model_agent.py
│               insights_agent.py · scenario_agent.py · briefs.py
├── jobs/       runner.py  (training in a separate process: timeout + memory cap)
├── state/      run_state.json · actions.jsonl · llm_audit.jsonl · llm_cache/
├── artifacts/  golden/ (cached champion .nc + bundle) · runs/
├── api/        main.py · routes.py · errors.py
├── cli/        mmx.py   (manual mode: `mmx repair --plan plan.json`, `mmx fit --mode quick`)
├── ui/
└── scripts/    preflight.py · warmup_sampler.py
```

---

## 4. Agents — each is a loop, not a prompt

Every agent follows the same contract:
**Observe** (read state + tool outputs) → **Plan** (choose from allowed tools for this stage) → **Act** (typed tool call) → **Verify** (deterministic check) → repeat / finish / escalate.

**Stop rules (all agents):** max 3 iterations per stage · token/call budget per stage · **oscillation detection** (attempt *n* undoes attempt *n−2* → escalate immediately) · any Tier 2 action → pause for approval.

**Diagnostic Brief (on escalation):** what was tried, metrics after each attempt, why it stopped, 2–3 options with trade-offs. Rendered in the approval inbox.

| Agent | Loop | Verifier |
|---|---|---|
| **Supervisor** | Knows current stage; exposes only that stage's tools; can't skip gates | State-machine transitions |
| **Data Agent** | Profile all files → map schemas & channel taxonomy → run checks → propose fix codes → apply to working copy → re-validate until clean | Validator suite (§7) |
| **Model Agent** | Quick fit → read diagnostics → diagnose cause → propose one change (prior, grouping, control, Fourier order) → refit → compare on locked scorecard; also converts business intuition / lift tests into priors | Locked scorecard (§9.7) — agent cannot edit it |
| **Insights Agent** | Classify intent → choose tool(s) → compose answer from tool outputs | **Numeric grounding gate**: every number in the answer must appear in that turn's tool outputs, else reject + regenerate once, else return the tool table only |
| **Scenario Agent** | Translate goal ("+10% revenue for Brand B") → goal-seek tool → explain result with uncertainty and range warnings. Lives in the **Scenario Planner tab**; the Insights chat hands off to it when a question is prescriptive (budget, target, cut) | Optimizer constraint checks |

---

## 5. Agentic vs deterministic across the MMX cycle

| Stage | Agent does | Deterministic core | Human gate |
|---|---|---|---|
| Ingest & profile | Schema mapping across brand files, channel taxonomy harmonisation | Type/date parsing, profiling stats | — |
| Validate | Chooses checks, explains findings in plain English | Validators, CPM benchmark bands | — |
| Repair | Proposes fix codes, loops until checks pass | Fix executor on working copy | Tier 2 items |
| Granularity / features | Suggests groupings, controls | Aggregation rules, adstock/Hill, VIF | Groupings, interpolation |
| Priors & calibration | Turns lift tests / intuition into priors | Clamping, prior predictive check | **Approve** |
| Fit & diagnose | Diagnoses, proposes next experiment | Sampling, R-hat/ESS/divergences, holdout | — |
| Model selection | Ranks candidates, writes rationale | Locked scorecard | **Approve champion** |
| ROI & optimizer | — | **100% deterministic** | Approve constraints |
| Insights Q&A | Routes, calls tools, narrates | Query + scenario functions | — (read-only) |
| Scenario planning | Goal → tool, explains | Optimizer / goal-seek | Save scenario |

---

## 6. Governance: tiers, modes, escalation

**Action tiers** — gates are about *meaning*, not undo (raw is immutable, so almost everything is technically reversible):

- **Tier 0 — Read-only, auto:** profiling, validation, diagnostics, queries.
- **Tier 1 — Mechanical with deterministic proof, auto + logged + one-click undo:** taxonomy aliasing (`FB`/`Facebook` → `Meta`), unit fix only when a clean power-of-10 factor (e.g. 10⁵ = lakhs) is **corroborated** (source metadata / a confirmed unit mapping / the same factor consistent across files and periods) — otherwise it is a Tier 2 proposal; **exact**-duplicate **flagging** (adds `is_duplicate` flag column; the working-copy filter excludes flagged rows by default and can be toggled in any view; raw rows are never removed), date-format normalisation.
- **Tier 2 — Changes what the model means, approval required:** umbrella spend allocation, stockout masking, excluding / grouping / dropping a sparse channel, monthly→weekly disaggregation of media, interpolation of controls, true-zero vs missing decisions, prior changes & lift calibration, champion promotion, optimizer constraints.

**Per-stage modes:** **Auto** (agent acts, Tier 2 still gated) · **Assist** (agent proposes, human approves everything) · **Manual** (human calls the same tools via UI or CLI). Switchable any time; switching never loses state.

> **What no agent can do — enforced in code, not in prompts:**
> write to raw data · edit or see the locked scorecard's rules or the final holdout · approve its own Tier 2 action · emit a number not produced by a deterministic tool · make a comparative claim the posterior doesn't support · call a tool outside its current stage.

**Tier 2 is a two-step execution, bound to exact parameters:**
1. Agent calls `propose_*` → returns a proposal: exact parameters, evidence, expected consequences, **before/after preview** (e.g. rows affected, spend moved, ROI shift).
2. Human approves → system issues an approval token tied to a **hash of those exact parameters + run ID + dataset version + approving user + expiry** (e.g. 30 min), so an approval can't be reused in a different run, on a changed dataset, or later. The executing tool refuses to run without a matching token. If the agent changes anything after approval, the hash no longer matches and a new approval is needed.

This prevents "approve the whole agent recommendation" without seeing what actually changes.

**Approval UX:** batched approvals, each with evidence (chart / numbers / rule fired) and the before/after preview, to avoid rubber-stamping.

---

## 7. Data contract & edge cases

### 7.1 Contract

| Level | Fields | If missing |
|---|---|---|
| **Mandatory** | date, KPI (sales **volume preferred**; value accepted), brand ID, ≥1 media spend column | `blocked` + downloadable template + exact missing fields |
| **Recommended** | **net realised price (₹/unit, by brand × channel)** — required for revenue from a volume model; price index alone supports elasticity only; contribution margin by brand × channel; promo depth, display/feature flag, weighted distribution, impressions/GRPs | `warn` — states the specific bias (e.g. "promo lift will be attributed to media") |
| **Optional** | competitor SOV, OOS %, events, brand tracker, ratings | `info` |

### 7.2 Edge cases

| Case | Detection | Handling |
|---|---|---|
| Truncated / incomplete file | Broken date sequence, partial last period, row-count vs expected | Flag; partial edge periods flagged not dropped |
| Duplicates — exact | Every column identical | Tier 1: `is_duplicate` flag + default working-copy filter (toggleable); raw untouched; listed in manifest |
| Duplicates — same key, different values | Same date × brand × channel, different numbers | **Tier 2**: may be legitimate campaign-level rows. Ask for reconciliation (sum / keep latest / investigate) unless a source-specific rule exists |
| Missing weeks | Gaps in date index | Flag; impute only controls with approval; never impute KPI |
| Wrong values | Negative spend, future dates, clicks > impressions, CPM outside band | Flag; fix only with deterministic proof, else ask |
| Unit errors | Lakhs vs ₹ via implied CPM (clean 10ⁿ factor); value vs volume | Tier 1 only if the factor is corroborated; a CPM anomaly alone is evidence, not proof → Tier 2 |
| **GST** | Sales incl. vs excl. GST across files (≈ fixed % gap) | Tier 2 — harmonise to one basis |
| **Sell-in vs sell-out** | GT secondary sales: lag + quarter-end stuffing spikes | Flag as limitation; prefer sell-out / retail audit if available; add lag structure |
| **Zero spend** | True zero vs missing indistinguishable from data | **Always Tier 2** — never guessed |
| Sparse channel | Active in few weeks; posterior ≈ prior | Tier 2: group / wider prior / exclude-with-flag |
| All-zero / constant channel | Zero variance | Excluded from model with flag (cannot be estimated) |
| Zero spend, non-zero impressions | Barter / bonus / PR | Model on impressions; ROI on spend; flag cost understatement |
| **Stockouts** | Sales collapse while media on; OOS % | Tier 2: **mask from likelihood** (also required because log(0) is undefined) |
| **Daily → weekly** | Inferred frequency | Sum: spend, sales, impressions · volume-weighted mean: price, promo depth · mean: distribution · max: flags · fixed week-start · partial edge weeks flagged |
| **Monthly data** | Inferred frequency | Media: never spline; use flighting/GRP calendar or equal split as flagged assumption (Tier 2). Controls: step/linear interpolation (Tier 2). All-monthly: model monthly — but 36 points for 7+ channels is too few → group channels, pool across brands, lean on priors, say so |
| Mixed granularity across brands | Per-file frequency | Align to coarsest common grain or disaggregate with calendars (Tier 2) |
| Fiscal vs calendar | Indian FY (Apr–Mar) vs calendar weeks | Explicit mapping table |
| Pre-launch rows | Brand/variant not yet launched | **Missing (masked), never zero** |

---

## 8. Synthetic data (`synth/`)

### 8.1 Company
Fictional FMCG company, 156 weeks, Monday-start weeks. Pseudonymised (`Brand_A…`) in everything sent to the LLM.

| Brand | Category | Role in demo |
|---|---|---|
| A — Premium shampoo | Personal care | Digital-heavy; has retail media |
| B — Mass toothpaste | Oral care | TV-heavy, **always-on** (identifiability problem) |
| C — Biscuit | Foods | Promo-driven: TPR depth + display/feature, pantry-loading dips |
| D — Juice | Beverages | Strong summer seasonality, full history |
| E — New variant (e.g. juice line extension) | Beverages | **Cold start**: launches at week ~130, distribution ramp, pre-launch rows masked |

Category is a label, not an estimated level (§9.1): only Beverages has two brands. Optional extension if runtime allows: add one brand each to Personal Care and Foods, which switches the category level on.

**Sales channels:** General Trade · Modern Trade · E-commerce · Quick Commerce.
**Media and marketing activity, by type** (the `type` tag is part of the channel taxonomy the Data Agent maps to):

| Type | Channels in the synthetic data | Exposure input | Notes |
|---|---|---|---|
| ATL | TV; **Other ATL** = print + OOH (+ radio/cinema if present), combined | GRPs for TV; **spend proxy** for Other ATL (impression estimates are weak) | Long carryover (adstock prior allows longer decay); short-term MMM under-credits brand building — stated |
| Digital | YouTube, Meta, Search, Influencer | Impressions / clicks / reach | Brand-level national |
| BTL, consumer | **Activation** = sampling + in-store activation + events, combined | Spend proxy | **Regional and sporadic** (planted: 3 states × 4 weeks, twice). In a national model it's diluted → expected result is "not measurable from data" → geo-test recommendation (§20.4) |
| BTL, trade | Promo depth (TPR), display, distribution, GT schemes | As controls (§9.2) | Already modelled |
| Retail media | Amazon Ads (E-com only), Blinkit Ads (Q-com only) | Impressions | Cell-specific |
| CRM | SMS/WhatsApp: out of MVP scope | — | Roadmap |

**TTL** (an ATL ad with a QR code or landing page) is a creative mechanism, not a channel: its spend sits in the ATL channel. QR scans / landing-page visits are **caused by** the media, so they are never used as a control (post-treatment bias); at most a diagnostic.
**Controls:** price index, TPR depth, display/feature flag, weighted distribution, OOS %, festive pulses (Diwali T−2…T+1, Holi, summer), competitor SOV, brand tracker (monthly).

### 8.2 Generating process deliberately ≠ fitting model
So that ROI recovery is a real test, not a tautology:
- Weibull adstock in the data; geometric in the model
- Promo × TV interaction (not in the model)
- Heavier-tailed noise
- A small unobserved demand confounder correlated with festive TV
- Retail media spend that partly *follows* demand (reverse causality)
- Budget partly set from last-quarter sales (feedback loop)
- Cross-brand halo from an umbrella campaign (modelled)
- Mild cannibalisation between D and E (**not** modelled — deliberate misspecification test)

### 8.3 Planted data problems (Data Agent test set)
1. Taxonomy drift: `FB` / `Facebook` / `Meta`
2. One brand's spend in ₹ lakhs (10⁵ factor)
3. Missing weeks + duplicate rows
4. Two stockout spells (sales −85%, media on)
5. Unallocated umbrella festive TV spend
6. GT sell-in lag + quarter-end stuffing spikes
7. Monthly brand tracker; one brand's digital spend delivered monthly
8. Influencer active in very few weeks; one channel all-zero
9. GST-inclusive sales in one file
10. Pre-launch zeros for Brand E (must become masked)

### 8.4 Planted modelling problems (Model Agent test set)
TV & YouTube flighted together (collinearity) · promo timed with TV bursts · always-on TV for Brand B · a control with implausible sign under naive spec · baseline collapse under over-flexible seasonality · Brand E prior-dominated.

### 8.5 Sealed truth
`sealed_truth.json` (never readable via tools): true adstock/Hill params, true contributions; true ROAS and profit return per **brand × national media**; true **contribution by cell** for national media (no cell-level ROAS); true ROAS per cell for **retail media**; list of planted problems with locations. Used only by `eval_harness.py`.

---

## 9. Modelling methodology

### 9.1 Hierarchy
`Company (one prior per media type) → Brand → Sales channel (cell)`. Units = brand × sales channel cells.

**Why no estimated category level:** with only 1–2 brands per category, a category-level variance is effectively unidentified — the hierarchy would exist in the code but share no real information. Category is kept as a label (and a Beverages sub-pool for D and E, where two brands exist). If more brands per category are added later, the category level switches on without changing anything else.

**What each level of the model is estimated at:**

| Variable | Level |
|---|---|
| National TV, YouTube, Meta, Search, Influencer — response curve (β, adstock, Hill) | **Brand** |
| How national media lift splits across sales channels | Brand × cell **deviation**, small and pooled to zero |
| Amazon Ads / Blinkit Ads | E-com / Q-com cell only |
| Price, promo, distribution, baseline | Brand × cell |
| Seasonality | Brand × cell, partially pooled |

**Key point for the interview:** four sales-channel rows per brand-week are **not** four independent observations of national TV. More rows ≠ more information; pooling cannot create variation the data doesn't have. Hence brand-level media response, errors correlated across a brand's cells (below), and cell deviations only as far as the data supports them. Population scaling is **not** used (meaningless for channel cells); each cell is scaled by its own mean baseline sales so small cells (Q-com) aren't swamped by GT. If a geo (state) version is built later, scale by target universe (households / 18+), not total population.

### 9.2 Model (log-linear, per cell b,c, week t)

```
log(Y_bct) = α_bc + trend_bc(t) + Fourier_bc(t) + Σ_k γ_bck · Festive_kt
           + β_wd,bc · log(WD_bct)
           + β_price,bc · log(PriceIndex_bct)
           + β_tpr,bc · Hill(TPR_bct) + β_disp,bc · Display_bct + Σ_l δ_l · TPR_bc,t−l   (post-promo dip)
           + β_comp · CompSOV_bt
           + Σ_m β_bm · w_bcm · Hill_bm( Adstock_bm( e_bmt ) )          (national media, EXPOSURE)
           + β_rm,bc · Hill( Adstock( r_bct ) )                           (retail media, own cell only)
           + ε_bct


η_b·m ~ Normal(0, σ_η) across a brand's cells, σ_η small
w_bcm = exp(η_bcm) / Σ_c s_bc · exp(η_bcm)        s_bc = cell's share of brand sales in a pre-declared
                                                    reference period (first 52 weeks), computed before fitting,
                                                    frozen for estimation AND optimization, Σ_c s_bc = 1 asserted
      → sales-weighted average multiplier is exactly 1, so β_bm is the brand-level response
        (the arithmetic, sales-weighted mean — zero-sum η alone only fixes the geometric mean)

ε_b·t ~ (1 − p) · MVN(0, Σ) + p · MVN(0, κ² Σ)     Σ correlated across a brand's 4 cells (LKJ prior)
      p ~ Beta(1, 19) (≈5% outliers), κ > 1 (e.g. fixed 3–5)
      → robust to outliers AND finite expected sales after exponentiating
      → the 4 cells share weekly shocks and are NOT counted as 4 independent observations
```

**Why not Student-t (v1.3):** on the log scale, a Student-t error has no finite exponential moment — E[exp(ε)] = ∞ — so exp(prediction) gives a median, not a mean, and expected incremental revenue is undefined. A two-component Gaussian mixture keeps robustness with finite moments. Fallback if the mixture samples poorly: plain multivariate Gaussian on log sales plus the Data Agent's explicit outlier flags.
**Expected sales (exact, per cell c, per posterior draw)** — the exponential moment of each component, then mixed. Plugging the mixture's average variance into one exponential is **wrong**:

`E[Y_c] = exp(μ_c) · [ (1 − p) · exp(½ Σ_cc) + p · exp(½ κ² Σ_cc) ]`

One deterministic function `mixture_expected_value(mu, var_cc, p, kappa)` used everywhere (ROI, Shapley, optimizer); unit-tested against Monte Carlo. Predictive intervals: sample the component indicator **jointly** for the brand-week and draw from the multivariate normal, preserving cross-cell covariance.
**Known limitation:** the outlier regime is shared by a brand's 4 cells in a week — right for common demand shocks, but it won't absorb a single-channel data glitch. Those are caught upstream by the Data Agent's flags.

**KPI and price inputs:**
- **Volume model:** needs reliable volume. Revenue = volume × **net realised price per unit** (₹, by brand × channel), on the same GST / discount / trade-adjustment basis as any reported sales value.
- **Revenue model:** needs sales value (or reliable monetary price); changes the price-sign check (§9.7).
- **A price index alone** (e.g. 105) supports elasticity modelling but **cannot** reconstruct revenue — without monetary price, a volume model reports volume contributions only, and revenue ROAS is unavailable (flagged, not guessed).

**Exposure vs spend:**
- `e_bmt` = exposure: GRPs (TV), impressions (YouTube, Meta, retail media), clicks or impressions (Search), reach/posts (Influencer). Spend and exposure are not interchangeable — the same ₹10 lakh can buy 10M or 15M impressions.
- **Spend is only the cost side:** ROAS and profit return divide by spend.
- Where exposure is missing or unreliable, spend is the proxy — flagged per channel in the model card.
- The optimizer works in spend; it converts spend → exposure with each channel's recent cost rate (CPM / cost per GRP), **assuming a constant cost rate within the allowed range** (stated; inventory inflation at higher spend is a known limitation).

**Why not a shared brand-week shock term (v1.2):** a free `u_bt` lives at exactly the same brand × week level as national media, so it can soak up the media signal. Correlated errors across cells give the same protection against overconfidence without competing with media. A sensitivity fit (independent errors vs correlated) is run, and media posteriors must be stable across the two.

- Stockout / pre-launch / excluded weeks are **masked from the likelihood**.
- Distribution enters with an estimated elasticity (not fixed at 1); log-linear form makes media scale with shelf presence — media can't sell what isn't on the shelf.
- **Media:** β_bm ≥ 0 (HalfNormal-type priors), pooled across brands toward a company-level prior per media type (Beverages sub-pool for D/E). Adstock and Hill are shared at brand × media (a property of the media, not the sales channel).
- **Retail media** enters only its own cell (Amazon → E-com, Blinkit → Q-com).
- **Cross-brand halo (in the equation):** `+ Σ_{j≠b} γ^halo_b · Hill(Adstock(U_t))`, where U_t = umbrella-campaign exposure; γ^halo_b ≥ 0, HalfNormal with a small scale, pooled across brands. It is its own Shapley group.
- **Cannibalisation (D ↔ E) is NOT modelled** — it is planted in the synthetic data as a **deliberate misspecification test**: we show how much it biases E's ROI, rather than claiming to recover it.
- **Roadmap alternative (mention, don't build):** two-part model — (1) total brand demand with national media, (2) channel share of that demand with retail media and channel drivers. Separates demand creation from channel migration.
- **Seasonality:** Fourier order per cell, partially pooled; order selected on **rolling-origin validation only** — never the final 13-week holdout (§9.5). Festivals as date-based pulses (they move every year).
- **Parameterisation:** non-centred for all hierarchical terms; all inputs scaled.

### 9.3 Cold start (Brand E)
Media response and adstock borrow from the Beverages sub-pool (Brand D) and the company-level prior. Baseline cannot be borrowed — the distribution ramp is modelled explicitly so launch growth isn't credited to media. If posterior ≈ prior, the result is labelled **"prior-dominated — category estimate, not measured"** and excluded from optimizer recommendations unless the user opts in.

### 9.4 Endogeneity (MMM is observational — say so)

| Source | Bias | Response |
|---|---|---|
| Festive bursts | Festive demand → media | Festive pulses + seasonality selected on holdout |
| Promo timed with TV | Promo → TV | Promo terms in model; correlation flagged |
| Budget from past sales | Spend follows sales | **Not** a lagged-sales control — lagged sales contains past media effects, so controlling for it would remove real carryover. Instead: document the budget-setting rule, use a pre-treatment planning/demand signal if one exists (e.g. annual plan targets), sensitivity tests, calibration; limitation stated |
| Retail media bids follow demand | ROI inflated | Traffic/OOS controls, tight priors, bias disclosed |
| Launch distribution ramp | Distribution → media | Distribution/ramp control |
| Always-on channel | Unidentifiable | Prior + experiment; report "not measurable from data" |
| Stockout while media on | Media looks ineffective | Masking |

**Calibration (not "instrumental variables"):** experiment results become informative ROI priors (Tier 2). This is among the strongest ways to improve causal credibility, and the mechanism behind "iterate on business intuition" — but even a calibrated MMM remains conditional on its assumptions.

### 9.4a Calibration protocol (Model Agent — never "set YouTube to 2×")

1. **Check the estimand.** What did the study measure: sales lift, revenue lift, or brand awareness? Incremental ROAS or % lift? Which geography, which weeks, what uncertainty?
   - Awareness / brand lift **cannot** calibrate a sales ROI → agent declines and explains.
   - Short-term % sales lift ≠ long-run revenue ROAS → agent converts only with stated assumptions.
2. **Check overlap.** If the experiment period is inside the modelling window, its information is partly already in the data → widen the prior to avoid double-counting.
3. **Build the prior** centred on the converted estimate, with spread from the study's own interval (never tighter).
4. **Prior predictive check**, then fit calibrated vs uncalibrated → compare on the locked scorecard.
5. **Calibration proposal card** (evidence, conversion, prior, before/after ROI) → human approves the exact prior.
   Missing study info (e.g. no interval) → agent asks, does not invent one.
**Note:** splitting sales by channel does **not** add variation to national media (same series in every cell); real separation needs geo-varying spend or experiments.

### 9.5 Hyperparameters & evaluation layers
Max adstock lag, decay priors, Hill priors, ROI priors, Fourier order, likelihood. Small pre-declared search space; never selected by in-sample R².

**Three layers, so the Model Agent can't overfit the holdout by trying many models against it:**

| Layer | Period | Used for |
|---|---|---|
| 1. Training | Weeks 1 … ~130 (per fold) | Fitting candidates |
| 2. Rolling-origin validation | Successive folds inside weeks 1–143 | **All agent iteration and champion selection**: specs, priors, seasonality, controls; plus stability (ROI shouldn't flip when the first 26 weeks are dropped) and prior-vs-posterior shift |
| 3. Final untouched holdout | Last 13 weeks | Scored **once**, on the champion only. Locked from the agent's tools until a champion is approved |

After the final check, the champion is refit on all 156 weeks for reporting; the holdout score reported is the one from before the refit.

### 9.6 Sampling
PyMC + **nutpie**. Quick and full fits use the **identical model graph and priors** — only draws differ.
- Quick: 2 chains, ~300 tune / 300 draws (live loop) — **screening and directional diagnosis only**; quick-fit results are labelled 'preliminary' and can never pass the production scorecard or report final ROI
- Full: 4 chains, ~1000 tune / 2000 draws (pre-computed, cached)
- **Never MAP** for the hierarchical model (collapses group variances). ADVI only as a labelled rough preview.
- Warm-up compile before the demo. Meridian: future optional adapter, not in MVP scope.

### 9.7 Locked scorecard (rules of thumb — presented as ours, not industry standard)

| Check | Threshold | Note |
|---|---|---|
| R-hat | < 1.01 strict, < 1.05 acceptable | Channel above → ROI not reported |
| ESS / divergences | ESS in hundreds; 0 divergences | Divergences → reparameterise/scale |
| Holdout MAPE/WAPE (last 8–13 wks) | < ~15% brand level | Primary fit metric |
| In-sample MAPE | < ~10% brand level | Cells noisier |
| R² | Reported, not used for selection | Trend + season alone can give 0.9 |
| Residuals | No autocorrelation / festive structure | Structure → missing control |
| Baseline share | Category-plausible (FMCG often 60–85%) — varies widely with category, price and promo structure; a sanity band, not a law | Hard block < 20% |
| Control signs | Volume KPI: price < 0, distribution > 0. Revenue KPI: price sign depends on elasticity (10% price rise, 5% volume fall → revenue ≈ +4.5%) — check implied volume elasticity instead | Media can't go negative by prior; "squashed to zero" is the media warning |
| Media posterior vs prior | Flag heavy overlap | Data didn't inform |
| Collinearity | VIF reported as **warning**, not gate | Priors handle it in Bayesian MMM |
| Stability | ROI sign/rank stable across CV folds | |

### 9.8 Contribution decomposition
Log-linear contributions aren't additive, and one-at-a-time removal depends on the order (removing TV then YouTube ≠ YouTube then TV). Rule: **grouped Shapley counterfactual decomposition** — each driver group's contribution is its average marginal effect over all removal orders, which is order-independent and guarantees:

`Baseline + Σ contributions = Model prediction` (exactly, every week, every draw — Shapley efficiency)

The model prediction is not observed sales. Two views, both stored:
- **Statistical view:** contributions reconcile to the prediction; `Actual − Prediction` shown as a separate residual line.
- **Executive view:** residual folded into baseline, labelled **"base + unexplained demand"**, so the waterfall adds up to actual sales.

- **Scale:** Shapley runs on the **original-scale expected KPI**, never on log sales. Volume model: `f(S) = E[V | S] × P^net` for the revenue decomposition (price therefore acts twice — through volume and through the ₹ conversion — and both are captured); `f(S) = E[V | S]` for the volume decomposition. Revenue model: `f(S) = E[Revenue | S]`. E[·] uses the exact mixture expectation.
- Groups (14): TV, Other ATL, YouTube, Meta, Search, Influencer, Activation (BTL), Amazon Ads, Blinkit Ads, umbrella halo, promo (TPR + display + dip), price, distribution, festive/seasonality — competitor SOV is held at reference and not decomposed.
- **Reference ("removed") level per group** — stated in the model card:

| Group | Removed means |
|---|---|
| Media (national, retail) | exposure = 0 (adstock carryover from before the window also 0) |
| Promo | TPR = 0, display = 0, dip terms = 0 |
| Price | price index at its reference level (base / regular price, = 1) |
| Distribution | WD at a reference level (period mean), not 0 — log(0) undefined, and "no shelf" isn't a meaningful baseline |
| Festive / seasonality | pulses = 0, Fourier = 0 |
| Competitor SOV | period mean |

- Intercept and trend are never removed: they **are** the baseline. Actual − prediction residual is kept separate (see above).
- 14 groups → 2¹⁴ = 16,384 coalitions per draw: too many for exact Shapley on every draw. Default = **permutation-sampling Shapley** (e.g. 500 random orderings, common across draws), validated against **exact** Shapley on a subset of draws in Phase 4. Efficiency (contributions sum to the prediction) holds exactly for every sampled ordering, so reconciliation is unaffected. ATL / Digital / BTL / Retail / Trade **type-level** roll-ups are reported alongside channel level.
- Tested on synthetic data **with the planted promo × TV interaction**, where the truth is known.

---

## 10. ROI definitions (all computed over posterior draws, with intervals)

Naming is strict: **ROAS** = revenue per ₹ spent; **profit return** = contribution profit per ₹ spent; **m-** prefix = marginal (next ₹).

**Margin:** CM_bc = contribution margin by brand × sales channel (GT, MT, e-com and Q-com differ — retailer margins, commissions, fulfilment). If not supplied, brand gross margin GM_b is used for every channel and flagged as a simplifying assumption. Incremental profit = Σ_c incremental revenue_c × CM_bc. Breakevens use an **effective margin weighted by where the incremental revenue actually lands** — not the historical sales mix:

- Average: `CM^eff_bm = Σ_c,t CM_bc · ΔRev_bmct / Σ_c,t ΔRev_bmct`
- Marginal: same formula using the **marginal** revenue by channel at current spend (the channel mix of the lift can shift as spend rises)

Example: TV lift of ₹80L GT (30%), ₹50L MT (35%), ₹40L e-com (45%), ₹30L Q-com (20%) → CM^eff = 32.75%, not the brand's overall sales-weighted margin.

**Volume → revenue (volume model):**

`ΔVol_bmct = E[V_bct | actual media] − E[V_bct | media m = 0]`
`ΔRev_bmct = P^net_bct · ΔVol_bmct`     (net realised price held fixed between the two counterfactuals unless the scenario changes price)

Revenue model: ΔRev comes directly from predicted revenue. Implemented as separate functions: `incremental_volume()` → `volume_to_revenue()` → `revenue_roas()` → `profit_return()`, each unit-tested against the sealed truth.

**Reporting levels (what ROAS means where):**

| Level | Reported |
|---|---|
| Brand × national media | ROAS, mROAS, profit return, marginal profit return |
| Brand × sales channel × national media | Incremental revenue and **contribution share** only — there is no separate investment per channel, so no channel-level ROAS |
| Brand × sales channel × retail media | ROAS, mROAS, profit return (spend is genuinely channel-specific) |

| Metric | Definition | Profit breakeven |
|---|---|---|
| **Revenue ROAS** (investment cohort) | Revenue caused by spend **made in the window**, including its carryover after the window ÷ that spend. Carryover from earlier spend is excluded from both sides. Conversion below. | **1 / CM^eff** (e.g. 2.5× at 40%) |
| **Window media contribution** | All media effect present during the window, including carryover from spend before it. A contribution figure, **not** divided by window spend | — |
| **Profit return** | Σ_c Σ_t CM_bc · ΔRev_bmct / spend (= ROAS × CM^eff) | **1.0×** |
| **mROAS** | ∂ incremental revenue / ∂ spend at current spend | **1 / CM^eff,marginal** |
| **Marginal profit return** | mROAS × CM^eff,marginal | **1.0×** |
| **Promo ROI (net)** | (Profit_promo − Profit_base) / (discount/unit × V_promo + fees) | **0** (already net of cost) |
| **Distribution return** | Incremental gross profit from WD gain / cost of scheme or listing | **1.0×** |

Example: spend ₹100, incremental revenue ₹250, GM 40% → ROAS 2.5×, gross profit ₹100, profit return 1.0× → exactly breakeven. A "2× ROAS" channel at 40% GM is **losing money**.
Average vs marginal: a channel can have a good average return and a poor marginal one (it's saturated). Budget decisions use **marginal**.

Promo terms:
- Profit_promo = V_promo × (P_promo − COGS) − fees − post-promo dip loss − cannibalisation loss
- Profit_base = V_base × (P_base − COGS), V_base from the model's no-promo counterfactual
- The subsidised base (people who'd have bought anyway) is captured because base volume is now sold at the lower price. Most promos come out negative — a real insight, not a bug.
- Depth response is saturating (Hill on TPR): 10→20% off adds more than 30→40%.

Trade: GT distributor schemes move **sell-in**, not consumer demand — measured on sell-out where possible. Channel-specific trade (MT listing fees, e-com deal funding) attaches to its own cell.

Every metric is labelled with its breakeven in the UI and bundle.

---

## 11. Optimizer & scenario planning

**Response curves:** per brand × media, built by scaling each channel's **historical weekly flighting pattern** up/down over the planning window and simulating week by week (carryover included; post-window tail stated). Steady-state is a sanity check only; the 1/(1−α) multiplier holds only for unnormalised adstock.

**Simulation assumptions (the "baseline scenario"):**
- Non-media drivers — weighted distribution, price index, TPR/display, competitor SOV, festive pulses, seasonality — are **held at the same period last year** by default, or at user-supplied plan values (e.g. a planned distribution gain). The chosen basis is stored in `scenarios.json`.
- Because the model is log-linear, media lift scales with the baseline: the same spend produces more revenue in a quarter with higher distribution. This is why the assumption is stated, never implicit.
- Other media channels are held at their plan (current) spend while one channel's curve is traced.
- Opening adstock carries over from actual spend in the weeks before the window.

**Curve scope:** the optimizer works on **brand-total incremental revenue (sum across all sales-channel cells)**, since national media is bought at brand level. Per-cell curves are also stored for drill-down (e.g. "how much of TV's lift lands in Quick Commerce?"). Retail-media curves exist only for their own cell.

**Objective — profit, not revenue:**
- *Fixed total budget:* maximise **expected incremental contribution profit** = Σ_b Σ_c (incremental revenue_bc × CM_bc). With a fixed budget, spend is constant, so this is equivalent to maximising margin-weighted revenue — high-margin brands win ties.
- *Flexible budget (sizing / goal-seek):* maximise **expected incremental contribution profit − incremental spend**. Without subtracting spend, the optimizer would always spend more.

**Method:** SLSQP on a **smooth objective**: the expected value averaged across ~500 thinned posterior draws (sample-average approximation; differentiable because each draw's curve is). Risk-aware variant: expected profit with a **CVaR penalty** on the worst 10% of draws (sample-based; smooth enough via its standard auxiliary-variable form), or mean − λ·std as the simpler option. **Multiple starting allocations** (current, equal-mROAS, random within bounds); the best solution is re-checked independently (constraints satisfied, KKT/marginal-return equalisation, no better neighbour). **Quantiles (P10/P25/P50/P90) and P(hit target) are computed post-hoc** by evaluating the chosen allocation on all draws — never optimised directly, since quantiles are non-smooth. Result: **one allocation** + its outcome distribution.

**Constraints:** total budget · brand budgets fixed **or** fungible (two scenarios) · **budget pots by type**: ATL (brand team), BTL (trade marketing) and retail media budgets are not interchangeable by default; moving money between pots is an explicit user option · per channel 0.7×–1.3× current · no-extrapolation at the **weekly** level: each channel's planned weekly spend/exposure ≤ 1.2× its historical weekly max (a quarter can stay within its historical total and still create an unprecedented weekly spike) · every recommendation flags any channel operating in a **weakly supported** part of its response curve (few historical weeks near that level) · contractual minimums (TV upfronts, retail-media commitments) · inventory caps · brand-building floors (MMM under-measures long-term effects) · quarterly horizon with that quarter's seasonality.

**Modes:**
1. Within-brand reallocation (fixed budget)
2. Cross-brand portfolio reallocation (CMO view)
3. Goal-seek, two modes (the user picks; default = expected-target):
   - **Expected-target:** minimum spend so that *expected* revenue reaches the target → then report P(hit). Often near 50%, but not guaranteed — mean and median of the predictive distribution can differ.
   - **Probability-target:** minimum spend so that P(revenue ≥ target) ≥ e.g. 80% (a chance constraint, evaluated on the posterior draws) → always costs more.
   - Showing both side by side is the point: ₹X gets you there on average; ₹Y gets you there 4 times out of 5.
4. Budget sizing: spend up to marginal profit return = 1.0× (i.e. mROAS = 1 / CM^eff,marginal) or a hurdle rate

**What P(hit) means** (both computed; the second is the business default):

| Quantity | Includes | Answers |
|---|---|---|
| Posterior P(E[Revenue] ≥ target) | Parameter uncertainty only | "Is the model's expected outcome above target?" |
| **Posterior-predictive P(Revenue ≥ target)** — default | Parameter uncertainty + mixture demand noise (joint across cells) + spend→exposure cost-rate uncertainty where modelled | "Will we actually hit ₹100 Cr next quarter?" |
5. Cut scenario: smallest loss for an X% budget cut
6. Free what-if (JSON curves, no model needed)

Results always carry intervals; if the lift interval includes zero → "reallocation not proven." Prior-dominated cells excluded unless opted in.

**Scenario Agent example:** "What budget do I need to grow Brand B revenue 10%?" → goal-seek tool → required spend + split, mROI at that spend, P(hit target), out-of-range warnings → optionally saved to `scenarios.json`.

---

## 12. Outputs — portable, versioned JSON

Location: `artifacts/runs/<run_id>/export/` (golden copy in `artifacts/golden/export/`). Every file carries `schema_version`, `run_id`, `created_at`.

| File | Contents |
|---|---|
| `dataset_manifest.json` | Sources, contract results, fix recipe, lineage, exclusions list |
| `model_card.json` | Spec, priors, calibration inputs, scorecard, decomposition rule, limitations |
| `results_bundle.json` | Contributions (statistical + executive views) per brand × cell × driver; ROAS / mROAS / profit return at the reporting levels in §10 (brand × national media; brand × cell × retail media) and contribution share per cell for national media, all with intervals; **response-curve grids of posterior quantiles** + parameters with scaling constants; breakeven labels |
| `scenarios.json` | Saved scenarios (inputs, constraints, outputs) |
| `audit_log.jsonl` | Every agent + human action, approvals, every LLM payload |

All validated against JSON Schema; downloadable; any dashboard can run what-ifs by interpolating the grids — no model, no LLM needed.

---

## 13. Runtime safety & error handling

**Three run modes:** **Cached** (full fit from the night before; loads in seconds — what the demo shows) · **Quick** (live short fit, same spec) · **Full** (offline only).

- Training runs in a **separate process** with timeout + memory cap. OOM kills the child, not the server. On failure: "Fit stopped (timeout) — showing last cached model."
- Long jobs: async + SSE progress; no long blocking HTTP calls.
- Global exception handler → structured JSON error; per-stage React `ErrorBoundary`; stage status `ok / warn / blocked` with code + fix.
- State checkpointed after every step → failures **resume**, never restart.

### LLM Gateway
- **Limits:** Groq free tier is per-model RPM/RPD/TPM and has been changing — **read actual limits from the console and response headers; never hard-code assumptions.** Pin model names in config with a fallback model/provider.
- **Call budget:** LLM only at decision points; target < 50 calls per full demo.
- **Replay cache:** keyed by hash(stage, prompt); rehearsal fills it, demo replays at zero quota.
- **429:** honour `retry-after`, max 2 retries.
- **Circuit breaker:** 3 consecutive failures → session switches to deterministic mode with a visible banner.
- **Output safety:** never depend on the LLM returning perfect JSON. LLM proposes intent + tool + arguments → **Pydantic validates arguments** → Python executes → deterministic verifier decides success. One repair attempt on invalid output → deterministic fallback. Temperature 0. (Provider features for tool use / strict structured output vary by model — verify for the pinned model; the design doesn't rely on them.)
- **Privacy:** the LLM receives a small **context object** (stage, pseudonymised brand, dataset id, row count, issue list, allowed tools) — never the dataset. Column names, sheet names and cell contents are untrusted input, sanitised and never placed in instructions (prompt-injection defence). Payloads logged.
- **External-data policy:** even aggregated stats can be commercially sensitive, so LLM egress is a setting, not a default: `llm.egress = off | redacted | stats` (off = local-only / deterministic mode, or a local model through the same provider interface). Secrets from env/secret manager; audit retention configurable.

---

## 14. Evaluation harness

| What | Metric |
|---|---|
| Data Agent | Recall + false positives on 10 planted problems; **time from raw files to model-ready panel** (vs a manual baseline) |
| Model Agent | Iterations to champion; holdout accuracy; diagnostic pass rate; true vs estimated ROAS per brand × media **and interval coverage** (how often the 90% interval contains the truth); bias from the D↔E misspecification |
| Insights Agent | 30–40 golden questions (descriptive / diagnostic / prescriptive / out-of-scope / multi-turn): tool-selection accuracy, **numeric correctness vs sealed truth**, refusal precision, latency |
| Optimizer | Constraint violations (target 0); multi-start agreement; lift interval |
| Resilience | Full pipeline completes with the LLM disabled (all stages in Manual/deterministic) |
| Recovery, two levels | **Parameter** recovery (adstock, Hill, β) **and business** recovery (ROAS, profit return, contributions) — good coefficients don't guarantee good recommendations |

**Ground-truth consistency:** true Shapley contributions in `sealed_truth.json` are computed with the **same driver groups, reference levels, scale and margin definitions** as the fitted model — otherwise a definition mismatch gets misread as model error.

**Reproducibility:** every run records random seeds (generator, sampler, optimizer starts), pinned library versions (lockfile), model configuration and dataset hashes in `model_card.json`. Same environment + same seeds → same outputs.

---

## 15. Demo run-book

**Night before:** full fits → `artifacts/golden/` · `preflight.py` (cache files, bundle schema, Groq key + limits, ports) · rehearse once to fill the replay cache · record backup video.

**Live (≈20 min):**
1. **Data (ask 1):** drop messy files → agent harmonises, catches lakhs via CPM, flags stockouts/GST/sell-in, asks approval on umbrella allocation → clean panel + audit trail + "9/10 planted issues caught."
2. **Model (ask 2):** quick fit shows TV/YouTube collinearity + baseline collapse → agent diagnoses, proposes one controlled change at a time, refits, logs experiment table → user: "our lift study says YouTube ≈ 2×" → agent checks the estimand (sales or awareness? interval? overlap?) → calibration proposal card → approve exact prior → refit → "this exact spec, fully sampled last night" → **true vs estimated ROAS with interval coverage**.
3. **Insights (ask 3):** "Which brands have the highest profit return from digital?" · "Why is Brand C promo ROI negative?" · "Is YouTube really better than TV for Brand A?" → grounded numbers, intervals, limitations · off-topic question refused.
4. **Scenarios (ask 3, Scenario Planner tab):** "We have an extra ₹5 Cr — where should it go?" → portfolio optimizer on profit, one allocation + P10–P90, marginal returns, constraints shown · "What budget does Brand B need for +10% revenue?" → goal-seek with P(hit), baseline assumptions shown · save → `scenarios.json` → download the export folder.

**Screens (5):** Pipeline · Data workspace (issues, proposals, approvals) · Model workspace (candidates, diagnostics, comparisons) · Results (contributions, ROAS, profit return, intervals) · Copilot (chat + scenarios). The point of every screen: what the agent did, why, what the verifier found, whether approval is needed.

**Deliberate failure moments:** broken file → graceful `blocked` + template · Groq key removed → banner, Manual mode, work continues · fit timeout → cached model fallback.

**Scripted moments (rehearsed, not improvised):**
- **The planted issue the agent doesn't auto-fix:** the lakhs unit error with no corroborating metadata. The CPM anomaly is evidence, not proof → Tier 2 proposal with the evidence → human approves → fixed. Point to make: the system *asked* instead of guessing.
- **Worked calibration example:** analyst uploads `lift_studies.csv` (schema: study_id, brand, channel, metric_type ∈ {sales_lift_pct, incremental_roas, awareness_lift}, estimate, ci_low, ci_high, start, end, geography).
  1. First study is **awareness lift** → agent declines: "measures awareness, not sales; can't calibrate ROAS" → recorded as `rejected: estimand_mismatch` so it is never re-proposed for that run.
  2. Second study: YouTube incremental ROAS 2.0× (1.4–2.6), 6 weeks, 4 states, inside the modelling window → agent flags overlap and widens the prior → proposal card shows the prior, prior-predictive check, and before/after ROAS → human approves → refit → scorecard comparison.
- **Comparative claim caught:** ask "Is YouTube better than TV for Brand A?" where intervals overlap → the answer says "not distinguishable: P(YouTube > TV) = 0.62" instead of "yes".

**Deck:** 6–8 slides — problem, architecture, agent vs deterministic map, hierarchy & model, ROI & optimizer, guardrails, results, limitations.

---

## 16. Build order (always demo-able at each step)

| Phase | Build | Done when |
|---|---|---|
| 1 | `synth/` generator + DGP + sealed truth + planted problems | Same seed → identical data; truth file reconciles with data |
| 2 | Contracts, profiler, validators, fix executor, granularity | **Manual CLI** turns raw files into a model-ready panel |
| 3 | PyMC hierarchical engine + diagnostics; nutpie timed on the demo laptop | Champion passes scorecard; golden artifacts cached |
| 4 | ROI, contribution, optimizer, bundle | Contributions reconcile to actuals; optimizer passes constraint checks |
| 5 | Tool registry + supervisor + LLM gateway | Agent runs a bounded loop end-to-end; LLM-off mode still completes |
| 6 | Four agents + eval harness | Measured improvement vs manual workflow |
| 7 | FastAPI + React UI | Full local analyst experience |
| 8 | Tests, docs, rehearsal, backup video, deck | Reproducible GitHub repo |

**Engines:** build **PyMC only** behind `engines/base.py` (`fit`, `diagnostics`, `predict`, `contributions`). A Meridian adapter is optional and only if time is left — one credible engine beats two half-built ones.

**Three things to protect throughout:** the agent is not the model · the agent is not the data owner · the chatbot is not the insights engine.

---

## 17. Known limitations (state them before they're asked)

- MMM is observational; without experiments ROIs are conditional on model assumptions.
- Long-term brand effects are under-measured; floors in the optimizer compensate, not solve.
- GT sell-in data distorts timing; sell-out preferred.
- Retail media ROI likely inflated by demand-following bids.
- Always-on and prior-dominated channels are reported as such, not as measurements.
- Synthetic data validates the pipeline, not real-world accuracy.
- Cross-brand cannibalisation is not modelled (tested as misspecification).
- Category-level pooling is not estimated with 1–2 brands per category.
- Profit metrics use brand gross margin when channel contribution margins aren't supplied (flagged).
- Lognormal mean correction depends on the error model being right in the tails.

---

## 18. Open items

- [ ] Confirm Groq free-tier limits for chosen models in the console
- [ ] Time nutpie quick/full fits on the demo laptop — **budget: quick fit < 2 min end-to-end, else pre-bake the quick fit too**
- [ ] Time Shapley decomposition on the demo dataset — **budget: < 10 min for the cached artifact; else reduce orderings (e.g. 500 → 200) and record the variance trade-off**
- [ ] Time the optimizer (multi-start) — **budget: < 30 s per scenario in the live demo**
- [ ] Measure the manual baseline (same synthetic files via CLI) for the before/after claim
- [ ] One-page agent vs deterministic diagram of the MMX cycle for the deck
- [ ] Interview date → decide what's live vs pre-baked
- [ ] Reuse list from Echo: fix codes, profiler, errors, bundle writer, engine base

---

## 19. Implementation notes (binding specs; not a design revision)

Edge cases found in final review. They refine how §9–§11 are coded; the architecture is unchanged.

**19.1 Channel weights for Brand E (launch).** Weeks 1–52 don't exist for E. Its `s_Ec` = a pre-declared launch channel mix (Brand D's reference-period mix, or a planned distribution forecast), labelled **prior-derived, not measured**. E's channel deviations η_Ec are fixed at 0 (pure brand-level response) until E has ≥ 26 weeks in every cell.

**19.2 Zero sales.** Never mask zeros automatically.

| Situation | Treatment |
|---|---|
| Confirmed stockout | Mask (Tier 2) |
| Pre-launch | Missing |
| Genuine zero demand in an active cell, rare | Tier 2: merge the cell with its nearest neighbour (e.g. Q-com into E-com) for that brand |
| Genuine zeros frequent | Out of MVP scope: hurdle model on the roadmap; cell excluded with flag |

The synthetic data plants one genuine-zero case to test this rule.

**19.3 Probability-target solver.** The empirical P(hit) is a step function of the allocation, so it is never a constraint in SLSQP.
- Single budget (sizing / goal-seek on total): **bisection** on spend, after checking P(hit) is monotonic over the allowed range.
- Multi-channel: optimise the allocation **shape** with SLSQP on expected profit, then bisect on its **scale**; or use a smooth (sigmoid) approximation of the indicator.
- **Common random numbers** across candidates; the final answer is re-checked on an **independent** set of predictive draws.

**19.4 Price in Shapley.** Removing the price group sets **both** the price index to 1.00 **and** net realised price to its reference (e.g. ₹110 → ₹100), so the direct ₹ effect is removed too. The index → ₹ mapping (reference price per brand × channel) is recorded in the model card.

**19.5 Investment-cohort ROAS, exact counterfactual.** For a window (e.g. Jan–Mar), Scenario A = actual exposures including prior months. Scenario B = same, with that channel's exposure set to 0 **only inside the window**; pre-window carryover is kept in both. Simulate both through the post-window tail. ΔRevenue_cohort = A − B; ROAS_cohort = ΔRevenue_cohort / window spend. Because Hill saturation is non-linear, cohort effects are **conditional on prior media history** and do **not** add up across cohorts. The UI states this.

**19.6 Beverages pooling.** No Beverages-specific variance is estimated. E borrows from **D's posterior** and the company prior: D's posterior is used as E's informative prior (sequential), with widened spread.

**19.7 Inactive / new channels.** 0.7×–1.3× of zero = zero, so new channels can never be switched on by those bounds. New-channel activation needs **human-set initial-investment bounds**, is marked **weakly supported**, and is excluded from automatic optimization unless explicitly enabled.

**19.8 Serial correlation.** Cross-cell correlated errors don't capture week-to-week correlation. The residual autocorrelation diagnostic stays on the scorecard; if serial correlation persists, the Model Agent may propose **one** AR(1)-error sensitivity fit. It may **not** keep raising the Fourier order to soak up residual structure (Fourier order is capped; holdout decides).

**19.9 Build sequence inside Phases 1–6: vertical slice first.** Synthetic data → profiling & validation → repair proposal + approval → model-ready panel → audit trail, working end-to-end with the Data Agent **before** the Model, Insights or Scenario Agents start.

**19.10 Data grain: three fact tables, never one wide join.**

| Table | Grain (unique key) |
|---|---|
| `sales_cell_week` | week × brand × sales channel |
| `national_media_week` | week × brand × media |
| `retail_media_week` | week × brand × sales channel × retail media |

The model reads the tables separately; national spend is never joined onto cell rows. A uniqueness test on each key, and a test that **Σ national spend in the panel = Σ in the source**, catch the classic ₹10L × 4 cells = ₹40L error. **Sales channel is mandatory for hierarchical mode**; without it, a **brand-national fallback** model runs (one cell per brand) and the UI says so.

**19.11 Two synthetic modes.** *Matched* (DGP = fitted model's functional forms): proves parameter recovery, convergence, interval coverage. *Stress* (Weibull adstock, promo × TV interaction, confounder, reverse causality, cannibalisation): proves business-level accuracy and robustness. Parameter recovery is reported **only** in matched mode, because Weibull and geometric decay parameters aren't the same quantity.

**19.12 Exact transforms.**
- Geometric adstock, normalised: `A_t = (1 − λ) · Σ_{l=0}^{L} λ^l · x_{t−l}`, L = 8 weeks, λ ~ Beta(2, 2). Normalisation keeps A on the scale of x.
- Exposure scaled per brand × media by its mean over non-zero weeks (frozen with the reference period).
- Pre-sample carryover: first L weeks are burn-in (used for adstock, excluded from the likelihood).
- Hill: `H(A) = A^s / (A^s + ec50^s)`, ec50 ~ LogNormal centred at 1 (the channel's typical scaled exposure), s ~ Gamma(3, 1) truncated at [0.5, 3].

**19.13 Mixture likelihood, explicit.** `z_bt ~ Bernoulli(p)`; `ε_b·t | z_bt ~ MVN(0, κ^{2 z_bt} Σ_b)`. The outlier regime is shared by a brand's cells in a week. p is shared across brands, Beta(1, 19); κ is fixed at 3 (estimating it is weakly identified). In PyMC, z is marginalised out (a mixture log-likelihood) so NUTS can sample.

**19.14 True minimum-spend probability target.** `min Σ x_i` s.t. `P(Revenue(x) ≥ T) ≥ 0.8` + all constraints, using a smooth sigmoid approximation of the indicator, common random numbers, multi-start, and verification on independent draws. The shape-then-scale method in §19.3 is kept as a **heuristic mode** and labelled as not guaranteed minimal.

**19.15 Cohort counterfactual: everything else fixed.** In both scenarios: post-window exposures (including the same channel's future spend), other channels, price, promo, distribution and seasonality are identical. Only the in-window exposure of the focal channel differs.

**19.16 Brand E thresholds use training data only.** The 26-week rule is checked per training fold (the last fold has ~14 post-launch weeks, so η_E stays 0 there). Sequential prior: E's prior = D's posterior for β, λ, ec50, **replacing** (not stacked on) the company prior, with variance inflated ×2.

**19.17 Multi-seed evaluation.** ≥ 10 seeds per mode. Metrics: matched-mode parameter recovery; stress-mode business recovery; 90% interval coverage; **optimizer regret** vs an oracle allocation computed on the true DGP; Data Agent **detection** accuracy and **repair** accuracy reported separately; unsafe-auto-repair count (target 0).

**19.18 Runtime safety.** Cached results are shown as current only if dataset hash, model spec hash and run provenance all match; otherwise a "previous run, may be stale" banner. State files are written atomically (write temp → rename) with a per-run lock. Reproducibility is promised **within declared tolerances** under a pinned environment, not bit-for-bit across hardware.

---

## 20. Adoption: getting marketers to trust and use the model

MMMs usually fail on adoption, not on statistics. The model is built, presented once, and ignored because nobody trusts it, it's stale by the next planning cycle, or it disagrees with what the platforms report. The system is designed against each of these failure reasons.

### 20.1 Who uses it, and for what

| User | Question they bring | What they see |
|---|---|---|
| CMO / marketing head | "Where should the next ₹5 Cr go across brands?" | Portfolio view: profit return by brand × media, reallocation with P(hit), one-page summary |
| Brand manager | "Is my YouTube working? Why did Q3 drop?" | Brand view: contributions waterfall, plain-language "why" cards |
| Media planner | "How much TV next quarter, and in which weeks?" | Response curves, saturation point, weekly plan within supported range |
| Finance | "Which spend actually makes money?" | Profit return vs breakeven, intervals, margin assumptions |
| Analyst | "Is the model right?" | Diagnostics, experiment log, audit trail |

Same bundle, five role-based views. Nobody has to read a posterior plot to get their answer.

### 20.2 Why MMMs don't get adopted, and the design response

| Adoption killer | Design response |
|---|---|
| **"Black box, I don't trust it"** | Every number on screen is clickable down to the tool call, data lineage and assumptions that produced it. Limitations are stated next to results, not in an appendix |
| **"It disagrees with Meta / Google's ROAS"** | A **reconciliation view**: platform-reported ROAS beside MMM incremental ROAS, with the reasons they differ (platforms count conversions that would have happened anyway, last-click double counting, no offline sales). This is the single most common adoption blocker and is answered head-on |
| **"The numbers keep changing"** | Refresh-to-refresh **change log**: any ROAS that moves more than a set band is flagged with the reason (new data, spec change, recalibration). Champion models are versioned; old versions stay viewable |
| **"Intervals confuse people"** | Plain language plus a decision label instead of raw intervals: *"7 in 10 chance this spend makes money"*; labels **Measured / Prior-dominated / Not measurable from data**; traffic-light against breakeven |
| **"It's out of date by the time we plan"** | The agents' time saving is what makes **monthly refresh** feasible instead of a once-a-year study. Faster development is the means; fresher models are why people keep using it |
| **"It doesn't fit how we plan"** | Outputs drop into existing tools: JSON bundle → Excel/Sheets/Power BI export of the plan; scenarios saved with their assumptions and owner; works with the LLM off |
| **"Nobody checks if it was right"** | **Closed loop:** each saved plan is compared with what actually happened next quarter (plan vs actual vs model forecast). Being right in public is what builds trust over time |

### 20.3 The trust ladder

Adoption is staged per team and per stage, not switched on at once:

1. **Preview:** the agent's suggestions are shown alongside the analyst's own work; nothing is applied.
2. **Assist:** the agent proposes, a human approves each step.
3. **Auto:** Tier 0–1 steps run automatically; Tier 2 always needs approval.

A team moves up a rung when the agent's track record on its own data earns it, for example when proposals accepted unchanged pass a threshold over a set number of runs.

### 20.4 MMM and experiments feed each other

Where the model is least certain (wide intervals, prior-dominated channels), the system **recommends a geo test** ("Brand B Meta is not measurable from history; a 6-week geo holdout in 4 states would resolve it"). Test results come back through the calibration protocol (§9.4a). Over time the model gets sharper exactly where it was weakest, and marketers see their own tests reflected in it.

### 20.5 Rollout and change management

- One **champion user per brand** for the first two cycles, with the analyst alongside.
- In-app glossary (ROAS vs profit return, marginal vs average, what an interval means) and guided starter questions in the copilot.
- Quarterly review where the plan-vs-actual result is presented, good or bad.

### 20.6 Adoption metrics (tracked from day one)

| Metric | Why |
|---|---|
| Active users by role per month | Is anyone beyond the analyst using it? |
| Questions asked; time to answer | Ask 3, measured |
| Scenarios saved; % of planned budget backed by a saved scenario | Is it used in real planning? |
| Recommendation acceptance rate (accepted / modified / rejected, with reason) | Trust, and where it breaks |
| Refresh cycle time (raw data → published model) | Asks 1 and 2, measured |
| Plan-vs-actual forecast error | Is it earning its trust? |

### 20.7 Time claims: measured, not asserted

The deck states before/after numbers only from the evaluation harness: the manual baseline is the same synthetic files cleaned and modelled by hand using the CLI (timed), against the agent-assisted run. Practitioner estimates from past client work may be quoted only if labelled as estimates.

### 20.8 In the demo

One adoption moment, from the brand manager's view: ask "Is YouTube working for Brand A?" → plain-language answer with a decision label → the **platform reconciliation** card explaining why Google reports a higher ROAS → "how sure are we?" → the system suggests a geo test to firm it up.

**19.19 Claim-type verifier (Insights Agent, second deterministic gate).** The numeric grounding gate checks that numbers exist in tool output; it doesn't check that the *claim* is supported. Every answer is tagged with claim types, each needing a specific statistic in that turn's tool output:

| Claim type | Required in tool output |
|---|---|
| Comparative ("X better than Y", rankings) | P(X > Y) from posterior draws, or the difference with its interval. If P is between 0.2 and 0.8, the answer must say "not distinguishable" |
| Profitability ("X makes money") | P(profit return > 1) |
| Trend / change ("dropped because…") | Shapley contribution change between the two periods, with interval |
| Causal recommendation ("move ₹ from X to Y") | An optimizer or scenario result, not a single ROAS figure |

Answers failing the check are regenerated once, else replaced by the tool table plus "the data doesn't support a firm conclusion".

**19.20 LLM-off behaviour per agent** (makes the §14 resilience row testable):

| Agent | With LLM off |
|---|---|
| Data | Deterministic validators + fix-code rules propose repairs; human approves in the same UI |
| Model | Fixed, pre-declared candidate sequence (e.g. base → seasonality order ±1 → grouped collinear channels) run against the scorecard |
| Insights | Chat becomes a **question menu** (pre-built query templates with dropdowns: brand, channel, period) |
| Scenario | **Fully functional**: goal-seek and optimizer are deterministic; only the narrative is missing |

**19.21 Optimizer edge cases.**
- **Infeasible constraints** (e.g. 0.7× bounds + weekly caps + minimums can't all hold): return `infeasible` naming the binding constraints, and offer relaxation in a stated order: weekly cap → per-channel band → pot boundaries. Never silently relax.
- **Local optima:** multi-start agreement is the primary defence (weekly caps and minimums make the feasible region less regular); the independent marginal-return check catches a bad solution.
- **Moving marginal breakeven:** CM^eff,marginal is recomputed **at each candidate allocation**, not held at current spend, because the channel mix of marginal revenue shifts as spend moves. Otherwise budget sizing overshoots.
- **Probability-target:** the §19.14 true minimum-spend solver is the **default**; shape-then-scale is the heuristic. If P(hit) is not monotonic in scale, fall back to a grid over scale (shape re-optimised per point) and report the non-monotonic region.

**19.22 Prior-dominated: one definition, whatever the prior's source.** A parameter is prior-dominated if its 90% posterior interval is wider than 0.8 × its 90% prior interval. With E's sequential prior from D, the comparison is against **D-derived prior** width, and E's results are always labelled **"borrowed from Brand D"** in the model card and UI, and stay out of the portfolio optimizer unless opted in.

**19.23 Model card notes.** (a) E's brand-level response is expressed relative to a prior-derived channel mix, so comparing β_E with β_D mixes two bases. (b) The price Shapley value in a revenue waterfall bundles the elasticity effect and the ₹ conversion; it is **not** "the revenue effect of changing price", which is a separate scenario. (c) Shapley efficiency holds exactly for any sampled ordering, so fewer orderings only add variance to individual contributions; reconciliation is unaffected.
