#!/usr/bin/env bash
# macOS / Linux: start the backend (run from the repository root)
set -euo pipefail
cd "$(dirname "$0")/../backend"
source .venv/bin/activate
python -m uvicorn mmx.main:app --reload --port 8000
