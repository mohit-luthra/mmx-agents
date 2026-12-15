# Architecture

## Layers

```
React workbench (pages: runs, overview, data quality, agent, approvals, browser, panel, audit, evaluation, settings)
        │  REST (/api), types generated from OpenAPI
FastAPI routers (auto-included from mmx/api/routers)
        │
RunService  ← the single execution surface (UI, CLI and agents all call it)
        │
 ┌──────┼───────────────┬──────────────────┬─────────────────┐
 │  Pipeline engine     │  Approvals        │  Agents          │  LLM gateway
 │  replay recipe on    │  HMAC tokens:     │  bounded loops   │  egress policy, sanitise,
 │  raw → working copy  │  params + run +   │  via tool        │  breaker, retry/backoff,
 │  → validators        │  dataset version  │  registry only   │  fallback provider, audit
 │  → panel builder     │  + user + expiry  │                  │
 └──────┴───────────────┴──────────────────┴─────────────────┘
        │
Run store (data/runs/<run_id>/): raw/ (read-only), state.json (atomic), actions.jsonl, llm_audit.jsonl, truth/ (synthetic only), panel/
```

## Key invariants

| Invariant | Where it is enforced |
|---|---|
| Raw files never change | `RunStore.write_raw` writes once, sets read-only, records a byte hash; test `test_raw_files_never_change_and_rows_never_deleted` |
| Rows are never deleted | `WorkingSet.flag` and `add_rows` only; exclusions are `_exclude` + `_flags`; changed values keep `orig_<col>` |
| Working copy is reproducible | `engine.build_working` replays the active recipe on raw files every time |
| Tier 2 needs approval | `RunService.apply_mechanical` refuses Tier 2; `apply_approved` verifies the token |
| Approvals can't be reused | Token signs proposal id, fix, params hash, run, dataset version, user, expiry |
| Agents can't act outside their stage | `tools.call` checks the tool's stage |
| LLM can't invent fixes | Data Agent accepts only option indices the validator offered; others are rejected and logged |
| No data rows reach the LLM | `gateway.sanitise` drops `rows/values/before/after`, strips control characters, caps lengths |
| A broken check never stops the pipeline | `engine.validate` wraps each validator; a failure becomes a visible issue |
| National spend counted once | Three fact tables at their own grain; spend reconciliation and unique-key checks in `panel.summarise` |

## Data Agent loop

```
observe  validate_dataset → open issues with fix options (excluding rejected/pending)
plan     LLM chooses an option index per issue (or deterministic default if the LLM is off/failing)
act      Tier 1 → apply_mechanical_fix (proof in the rationale)
         Tier 2 → propose_fix (goes to the Approvals inbox with a before/after preview)
verify   validate_dataset again: resolved / newly surfaced / open
stop     no progress, max iterations, oscillation, or pending approvals → Diagnostic Brief
done     build_panel → model-ready check
```

Every event carries a source badge: `live` (LLM), `replay`, `fallback`, `deterministic`.

## Synthetic data

`mmx/synth/dgp.py` simulates a log-linear volume model per brand × sales-channel cell: trend, seasonality, festive pulses, distribution and price elasticities, promotions with post-promo dip, brand-level national media (normalised geometric adstock and Hill saturation, cell weights with a sales-weighted mean of 1), cell-specific retail media and an umbrella halo. `stress` mode switches on Weibull adstock, a promo × TV interaction, a latent demand confounder, demand-following retail bids and D↔E cannibalisation.

`mmx/synth/truth.py` computes the sealed truth by counterfactual on the mean structure: national-media ROAS and profit return at brand level, contribution by cell, retail-media ROAS per cell. `mmx/synth/injectors/` plants 13 data problems.

## Error model

Every failure is an `AppError(code, message, fix, detail)` → JSON with the right HTTP status. The frontend's `request()` converts network failures and timeouts to the same shape; pages render an `ErrorNotice`; each page sits inside an `ErrorBoundary`.

## Model layer

```
panel/*.csv (three fact tables)
   → model/data.py       arrays at their own grain; frozen channel weights; out-of-window spend reported
   → model/jobs.py       separate process (spawn) + watchdog timeout; status.json per phase; sampling heartbeat
                         (draws done, divergences, last new draw) -> the API flags a stalled fit; Stop endpoint
       → engines/pymc_hier.py   build PyMC graph → nutpie (numba) → posterior
       → posterior.py           numpy mean structure, exact mixture expectation
       → roi.py                 ROAS / profit / mROAS / curves / recovery
       → scorecard.py           locked checks; certifies only full fits
   → data/runs/<id>/models/<model_id>/  spec.json, status.json, draws.npz, results.json
   → model/service.py    list, get (provenance + data-match flag), results, activate
```

| Invariant | Where |
|---|---|
| National media ROAS only at brand level; cells get contribution share | `roi.compute` |
| Revenue = net realised price × incremental volume | `roi.compute` |
| Expected sales use the exact two-component mixture expectation | `math.mixture_mean_factor`, tested against Monte Carlo |
| A quick fit can never certify ROI | `scorecard.certifies` |
| A fit crash never takes down the API | `jobs.launch` (spawned process, watchdog) |
| Every result names the model, data version and spec that produced it | `ModelVersion` provenance, Results header |

## Decision layer and agents

```
active model (draws.npz + the exact ModelData it was fitted on)   <- model/artifacts.py refuses stale data
   |-- model/shapley.py      grouped Shapley, revenue scale, exact reconciliation  -> decomposition.json (+ draws)
   |-- model/outputs.py      cached derived outputs (decomposition, ROI draws for P(X > Y))
   |-- scenario/simulator.py next quarter at last year's drivers; multiplier grids per channel (fast, every draw)
   |-- scenario/optimizer.py SLSQP multi-start on expected profit; goal-seek (expected / probability); checks
   |-- model/calibration.py  lift study -> estimand/overlap checks -> prior -> Tier 2 approval -> refit
   |-- model/diagnose.py     one-change candidates + advisories (collinearity, prior-dominated)
   |-- model/series.py       weekly actual vs predicted vs base (no media), holdout weeks marked
   |-- model/bridge.py       revenue bridge between two periods from Shapley draws (reconciles exactly)
   |-- model/promo.py        promotion / discount ROI: promo contribution vs discount cost
   '-- model/exports.py      results_bundle, model_card, dataset_manifest, scenarios, audit_log; change log (every spec difference); reconciliation
```

| Agent | Tools (stage) | Deterministic gate | Human gate |
|---|---|---|---|
| Data Agent | validate, apply Tier 1, propose Tier 2, build panel (data) | validator suite | Tier 2 fixes |
| Model Agent | diagnose_model, start_experiment, compare_models (model) | locked scorecard | champion choice, calibration priors |
| Insights Agent | roi_table, compare_channels, profitability, saturation, contribution_change, contributions, model_status, promo_roi, run_context, explain_concept (insights) | numeric grounding, claim-type verifier, rule/threshold, media-type and wording checks, knowledge citations | none (read-only) |
| Scenario Agent | the optimizer via a validated ScenarioRequest | optimizer checks + numeric grounding | saving a scenario |

Every agent works with the LLM off: Data and Model agents use deterministic defaults, Insights becomes a question menu, the Scenario planner is a form.

## Knowledge base and answer gates

`backend/mmx/knowledge/methodology.md` is the single source of truth for concepts, formulas and how to operate the workbench.
The Methodology page renders it; the Insights Agent's `explain_concept` tool retrieves sections by keyword scoring (the file
is small and curated, so no vector store). Every answer passes deterministic gates before it is shown
(`mmx/agents/verifier.py`):

| Gate | Fails when |
|---|---|
| Numeric grounding | a number is not in that turn's tool output at the precision written (small integers exempt, except inside a probability or threshold) |
| Claim type | a comparison lacks P(X > Y), "makes money" lacks P(profit return > 1), a "why" lacks a contribution change, a budget move lacks an optimizer result |
| Rules and thresholds | a stated probability or rule (e.g. "P(...) = 1") is not in the tool output or the cited section; a media is given the wrong type; a change is written as a double negative |
| Knowledge citations | a concept answer cites no section, or cites one that was not retrieved |

On failure the agent regenerates once with the reasons; then it shows the tool table or the cited passage itself.
