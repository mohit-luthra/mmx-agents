# Extending: add a feature by adding a file

Every extension point is a package with a registry. Drop a module into the package; it registers itself; `discover()` imports it. No existing file changes.

| To add | Create a file in | Register with |
|---|---|---|
| A data check | `backend/mmx/validators/` | `VALIDATORS.add(key, obj)` |
| A repair | `backend/mmx/fixes/` | `FIXES.add(key, obj)` |
| An LLM provider | `backend/mmx/llm/providers/` | `PROVIDERS.add(name, obj)` |
| An agent | `backend/mmx/agents/` | `AGENTS.add(key, obj)` |
| An agent tool | `backend/mmx/tools/` | `@tool(name, stage, tier, description)` |
| An API router | `backend/mmx/api/routers/` | expose a module-level `router` |
| A planted synthetic problem | `backend/mmx/synth/injectors/` | `INJECTORS.add(key, obj)` |

## Example: a new validator

`backend/mmx/validators/price_spike.py`
```python
from mmx.contracts.common import Severity, Tier
from mmx.contracts.data import FileRole
from mmx.validators import VALIDATORS, fix, make_issue


class PriceSpike:
    key = "price_spike"
    order = 72

    def run(self, ws):
        issues = []
        for name in ws.by_role(FileRole.TRADE):
            df = ws.active(name)
            spikes = df[df["price_index"] > 1.5]
            if len(spikes):
                issues.append(make_issue(
                    self.key, f"Price index above 1.5 in {name}", f"{len(spikes)} rows look like data errors.",
                    Severity.WARN, {"file": name},
                    [fix("MASK_ROWS", Tier.MEANING, "Exclude the rows.", file=name, rows=spikes["_row"].tolist(), reason="price_spike")],
                    rows_affected=len(spikes),
                ))
        return issues


VALIDATORS.add(PriceSpike.key, PriceSpike())
```

Restart the backend: the check runs on every validation, appears in **Settings > Installed plugins**, and the Data Agent can act on it, with no other change.

## Example: a new LLM provider

Any OpenAI-compatible endpoint takes about ten lines; see `mmx/llm/providers/groq.py`. Add its key to `core/config.py` and `.env.example`.

## Rules for new code

- Contracts first: add or extend a Pydantic model in `mmx/contracts`, then regenerate frontend types.
- Never delete rows or modify raw files; use `WorkingSet.flag`, `set_values` and `add_rows`.
- A fix that changes what the model means is Tier 2. Tier 1 needs a deterministic proof in its rationale.
- Raise `AppError` with a `fix` hint; never let an exception reach the user unhandled.
- Add a test in `backend/tests`.
