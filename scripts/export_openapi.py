"""Regenerate the frontend's API types from the backend contracts.

Run from the repository root:
    python scripts/export_openapi.py
    cd frontend && npm run gen:types
"""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "backend"))

from mmx.main import app  # noqa: E402

out = root / "frontend" / "src" / "api" / "openapi.json"
out.write_text(json.dumps(app.openapi(), indent=1), encoding="utf-8")
print(f"wrote {out}")
