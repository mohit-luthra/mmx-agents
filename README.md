# MMX Agents

**An agent-assisted Media ROI (marketing-mix) workbench for a multi-brand consumer goods company.**

A deterministic, auditable modelling core with four bounded AI agents on top. The agents make the analyst faster:
they prepare data, run model experiments, answer questions and plan budgets. They never change raw data, never
compute a number the user sees, and never approve their own actions. Every meaning-changing step needs a person to
approve its exact parameters, and the whole workbench runs with the LLM switched off.

## The brief, and how it is answered

| Goal | What the workbench does | Agent |
|---|---|---|
| Reduce time to the analytical dataset | Profiles raw files, runs 14 validators, applies mechanical fixes with proof and sends meaning-changing ones for approval, as a replayable recipe; builds the model-ready panel | Data Agent |
| Reduce time to the final model and iterate on business intuition | Reads a locked scorecard, refits one change at a time and keeps only improvements; turns lift studies into approved priors (calibration) | Model Agent |
| Let users query data and results and reach insights faster | Plain-language questions answered through read-only tools, checked by deterministic gates and cited to the methodology; budget goals turned into optimizer runs | Insights Agent, Scenario Agent |

## What is in the product

- **Synthetic company** with a sealed ground truth: 5 brands × 4 sales channels (general trade, modern trade, e-commerce, quick commerce), ATL / digital / BTL / retail media, promotions, price, distribution, 13 planted data problems.
- **Hierarchical Bayesian model** (PyMC, nutpie): adstock and saturation per channel, media pooled across brands, retail media in its own channel, umbrella halo, robust errors correlated across sales channels. Quick, validation (13-week holdout) and full fits in a separate process with a time limit, a sampling heartbeat and stall detection.
- **Results**: ROAS, profit return and marginal returns with 90% intervals and decision labels; actual vs predicted with the base line; Shapley contributions that add up exactly; revenue bridge between periods; response curves for every channel; promotion and discount ROI; calibration before / after.
- **Decisions**: a profit optimizer (better mix, portfolio, sizing, cut), goal-seek with expected or probability targets, profit waterfall by channel move, budget frontier; every solution checked (bounds, budgets, multi-start agreement, equal marginal profit, no better neighbour).
- **Adoption**: plain-language decision labels, platform-ROAS reconciliation, change log naming every difference between versions, recommended geo tests, portable JSON exports, and an in-app Methodology page.

## Agentic vs deterministic

| | Deterministic code | LLM | Person |
|---|---|---|---|
| Data | validators, fixes, recipe replay, panel build | chooses among each issue's fix options | approves meaning-changing fixes |
| Model | model, sampler, scorecard, ROI, Shapley | chooses and explains the next experiment | chooses the champion, approves calibration priors |
| Insights | read-only tools, all numbers, the answer gates | chooses tools, writes the answer | none (read-only) |
| Budget | simulator, optimizer, goal-seek, checks | fills a typed request, writes the narrative | saves a scenario |

## Principles enforced in code

1. **The LLM decides what; code does how.** All data changes, maths and checks are deterministic Python.
2. **Tools are the product.** Agents, the UI and the command line call the same typed service functions; Manual mode is the same path.
3. **Raw data is immutable.** Fixes are replayable recipe steps; rows are flagged, never deleted; changed values keep `orig_<column>`.
4. **Three action tiers.** Tier 0 read-only; Tier 1 mechanical with proof (logged, reversible); Tier 2 meaning-changing, approved with a token bound to the exact parameters, run, dataset version, user and expiry.
5. **Every answer is checked.** Numbers must appear in that turn's tool output; comparisons, profitability, "why" and budget claims need their statistic; stated rules and thresholds must match the methodology; concept answers must cite it.
6. **Fail safe.** Structured errors (`code`, `message`, `fix`), per-page error boundaries, retries for Windows file locks, an LLM circuit breaker with deterministic fallback, fits isolated in their own process.
7. **Minimum data to the LLM.** Summaries only, never data rows; egress is a setting (`off`, `redacted`, `stats`); every call logged with its payload.

## Quick start

Python 3.10+ and Node 20+. Full step-by-step instructions: **[docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)**.

```bash
# terminal 1: API
cd backend
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env  (optional: add an LLM key)
python -m uvicorn mmx.main:app --port 8000

# terminal 2: UI
cd frontend
npm install
npm run dev                      # open http://localhost:5173
```

Tests: `cd backend && python -m pytest -q` (includes a small real MCMC fit; about 20 minutes on a laptop).

## Repository map

```
backend/            FastAPI + Pydantic, package `mmx`
  mmx/core/           settings, errors, plugin registry, run store (atomic writes, locks, retries)
  mmx/contracts/      Pydantic contracts: single source of truth for the API and the TypeScript types
  mmx/synth/          synthetic company, data-generating process, sealed truth, planted problems (plugins)
  mmx/data/           loaders, taxonomy, working copy, profiler
  mmx/validators/     one file per check (plugins)
  mmx/fixes/          fix-code vocabulary (plugins)
  mmx/pipeline/       recipe replay, validation engine, panel builder, run service
  mmx/approvals/      approval tokens
  mmx/llm/            gateway and providers: groq, openai, anthropic, ollama (plugins)
  mmx/tools/          typed tool registry: the only surface agents can call
  mmx/agents/         bounded agent loops and the answer gates (verifier)
  mmx/knowledge/      curated methodology: definitions, formulas, method logic, how-to
  mmx/model/          model data, engines (plugins), posterior maths, ROI, scorecard, fit jobs, versions,
                      Shapley, bridge, weekly series, promotions, calibration, diagnosis, exports
  mmx/scenario/       plan simulator on posterior draws, optimizer and goal-seek, frontier, scenario store
  mmx/api/routers/    one file per router (auto-included)
  mmx/cli.py          Manual mode from the terminal
  tests/              reproducibility, detection, approvals, gateway, agents, model, optimizer, Shapley,
                      calibration, answer gates, knowledge retrieval, API
frontend/           React 18 + Vite + TypeScript; dependency-free SVG charts
docs/               setup guide, architecture, extending guide, design document
scripts/            run helpers and OpenAPI export
```

## Documentation

- [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md): setup, LLM keys, tests, everyday use
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the pieces fit, agent flows, answer gates
- [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md): the design specification (hierarchy, ROI, optimizer, governance, adoption)
- [backend/mmx/knowledge/methodology.md](backend/mmx/knowledge/methodology.md): the methodology as the app shows it (also the Methodology page)
- [docs/EXTENDING.md](docs/EXTENDING.md): add a validator, fix, provider, agent, tool or router by adding one file

Interactive API docs, with the backend running: http://127.0.0.1:8000/docs

## Known limitations

- MMM is observational: without experiments, ROI depends on the model's assumptions. Calibration with lift studies is the remedy.
- ROI is short-term (the plan period plus 8 weeks of carryover); long-term brand building is not credited.
- Channels that were always bought together cannot be separated from history alone; they are flagged with a recommended test.
- Retail media ROI may be inflated by demand-following bids; promotion costs cover discounts only (display and retailer funding are not in the data).
- Synthetic data validates the pipeline and the method, not real-world accuracy.
