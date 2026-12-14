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
