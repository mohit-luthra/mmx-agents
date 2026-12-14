#!/usr/bin/env bash
# macOS / Linux: start the frontend (run from the repository root)
set -euo pipefail
cd "$(dirname "$0")/../frontend"
npm run dev
