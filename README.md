# MMX Agents

**Agent-assisted Media ROI / Marketing Mix platform for a multi-brand consumer goods company.**

A deterministic, auditable MMX core with bounded AI agents on top. Agents make the analyst faster; they never touch raw data, never produce a number the client sees, and never become a single point of failure. Every meaning-changing action needs human approval of its exact parameters.

> **Release 1 (this version): data foundation and the Data Agent, end to end.**
> Synthetic company with sealed ground truth, data contract, 14 validators, 15 fix codes, replayable repair recipe, approvals, model-ready panel, Data Agent, multi-provider LLM gateway, React workbench, CLI and tests.
> Next releases add the hierarchical PyMC model, ROI and optimizer, and the Model, Insights and Scenario agents, each as plugins, without changing these files. See `docs/DEMO_SCOPE.md`.

## Start here

New to the project? Follow **[docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)**: every step from unzipping to pushing to GitHub.

Quick start for the impatient (Python 3.10+, Node 20+):

```bash
# terminal 1
cd backend
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python -m uvicorn mmx.main:app --reload --port 8000

# terminal 2
cd frontend
npm install
npm run dev                      # open http://localhost:5173
```

## What it does

| Ask in the case study | Where |
|---|---|
| Reduce time to analytical dataset | Data Agent: profile, detect, repair (Tier 1 auto with proof, Tier 2 to you), verify, model-ready panel |
| Reduce time to final model, iterate on intuition | Release 2: Model Agent + calibration protocol (`docs/DESIGN_DOC.md` §9.4a) |
| Faster insights for users | Release 3: Insights and Scenario agents with numeric grounding |

## Principles (enforced in code)

1. **LLM decides what; code does how.** All data changes, maths and checks are deterministic Python.
2. **Tools are the product.** Agents, the UI and the CLI call the same service functions.
3. **Raw data is immutable.** Files are stored read-only; fixes are replayable recipe steps; rows are flagged, never deleted; changed values keep `orig_<column>`.
4. **Three action tiers.** Tier 0 read-only, Tier 1 mechanical with deterministic proof (auto, logged, undoable), Tier 2 meaning-changing (approval token bound to exact parameters, run, dataset version, user and expiry).
5. **Fail safe.** Structured errors (`code`, `message`, `fix`), per-panel error boundaries, LLM circuit breaker and deterministic fallback. The whole pipeline runs with the LLM off.
6. **Minimum data to the LLM.** Sanitised issue summaries only; never data rows; egress is a setting (`off`, `redacted`, `stats`); every call logged with its payload.

## Repository map

```
backend/        FastAPI + Pydantic. Package `mmx`
  mmx/core/         settings, errors, plugin registry, run store (atomic writes, locks)
  mmx/contracts/    Pydantic contracts: single source of truth for the API and TS types
  mmx/synth/        synthetic company, data-generating process, sealed truth, planted problems (plugins)
  mmx/data/         loaders, taxonomy, working copy, profiler
  mmx/validators/   one file per check (plugins)
  mmx/fixes/        fix-code vocabulary (plugins)
  mmx/pipeline/     recipe replay, validation engine, panel builder, run service
  mmx/approvals/    approval tokens
  mmx/llm/          gateway + providers: groq, openai, anthropic, ollama (plugins)
  mmx/tools/        typed tool registry: the only surface agents can call
  mmx/agents/       bounded agent loops (plugins)
  mmx/api/routers/  one file per router (auto-included)
  mmx/cli.py        Manual mode from the terminal
  tests/            31 tests: reproducibility, detection on 8 seeds, approvals, gateway, agent, API
frontend/       React 18 + Vite + TypeScript; types generated from the backend OpenAPI schema
docs/           setup guide, architecture, extending guide, design doc, demo scope
scripts/        run helpers and OpenAPI export
```

## Documentation

- [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md): step-by-step setup, LLM keys, tests, GitHub
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the pieces fit, request and agent flows
- [docs/EXTENDING.md](docs/EXTENDING.md): add a validator, fix, provider, agent or router by adding one file
- [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md): full methodology (hierarchy, ROI, optimizer, adoption)
- [docs/DEMO_SCOPE.md](docs/DEMO_SCOPE.md): delivery plan, authenticity rules, rehearsal

## Interactive API docs

With the backend running: http://127.0.0.1:8000/docs
