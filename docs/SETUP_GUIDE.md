# Setup guide: from zip file to running app to GitHub

Follow the steps in order. Each step says what to type and what you should see. Commands are shown for **Windows (PowerShell)** first, then **macOS/Linux** where they differ.

---

## Part 0. One-time prerequisites

Install these once (skip any you already have):

| Tool | Version | Check it worked |
|---|---|---|
| Python | 3.10 or newer (3.11/3.12 recommended) | `python --version` |
| Node.js | 20 or newer (includes npm) | `node --version` and `npm --version` |
| Git | any recent | `git --version` |
| VS Code | any recent | opens normally |

On Windows, when installing Python tick **"Add python.exe to PATH"**.

---

## Part 1. Unzip and open in VS Code

1. Unzip `mmx-agents.zip` somewhere simple, for example `C:\Projects\mmx-agents` (avoid folders synced by OneDrive if you can).
2. Open VS Code, then **File > Open Folder...** and choose the `mmx-agents` folder (the one that contains `backend`, `frontend`, `docs`).
3. If VS Code asks "Do you trust the authors?", click **Yes**.
4. Open a terminal: **Terminal > New Terminal**. It opens in the `mmx-agents` folder.

You should see these folders in the Explorer panel: `backend`, `frontend`, `docs`, `scripts`.

---

## Part 2. Backend (Python API)

### 2.1 Create a virtual environment

```powershell
cd backend
python -m venv .venv
```

### 2.2 Activate it

Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
If you see *"running scripts is disabled on this system"*, run this once and try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Your prompt now starts with `(.venv)`.

### 2.3 Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Takes 1 to 3 minutes. It should end with "Successfully installed ...".

**Corporate network?** If pip fails with an SSL or proxy error, ask IT for the proxy settings or the company CA certificate, then:
```powershell
pip install -r requirements-dev.txt --proxy http://your.proxy:port
# or, with a CA file:
pip install -r requirements-dev.txt --cert C:\path\to\company-ca.pem
```

### 2.4 Create your settings file

```powershell
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

The app runs without any changes: the LLM is off and every agent decision is deterministic. To switch on an LLM, see Part 5.

### 2.5 Run the tests (recommended)

```powershell
python -m pytest
```

Expected: `51 passed` (two tests run small real model fits, so allow 3 to 6 minutes on the first run).

### 2.6 Start the backend

```powershell
python -m uvicorn mmx.main:app --reload --port 8000
```

Expected last line: `Application startup complete.`

Check it in a browser:
- http://127.0.0.1:8000/api/health shows `{"status":"ok", ...}`
- http://127.0.0.1:8000/docs shows the interactive API documentation

Leave this terminal running.

---

## Part 3. Frontend (React app)

1. Open a **second** terminal: click the **+** in the terminal panel.
2. Run:

```powershell
cd frontend
npm install
npm run dev
```

`npm install` takes 1 to 2 minutes the first time. `npm run dev` ends with `Local: http://localhost:5173/`.

**Corporate network?** If `npm install` fails on SSL or proxy:
```powershell
npm config set proxy http://your.proxy:port
npm config set https-proxy http://your.proxy:port
npm config set cafile C:\path\to\company-ca.pem
```

3. Open http://localhost:5173 in your browser.

---

## Part 4. Check everything works (5 minutes)

| # | Do this | You should see |
|---|---|---|
| 1 | Top right of the app | "LLM off · deterministic mode" (or your provider, if configured) |
| 2 | Runs page: seed 42, mode Matched, **Generate dataset** | You land on Overview: 11 files, 5 × 4 brands × channels, about 19 open issues |
| 3 | Sidebar: **Data quality**, click any issue | Evidence and fix options with Tier 1 or Tier 2 labels |
| 4 | Sidebar: **Data Agent**, **Start Data Agent** | A live transcript; ends "escalated" with about 9 changes awaiting approval |
| 5 | Sidebar: **Approvals**, **Approve and apply** each card | Each shows a before/after table first; the badge count falls to 0 |
| 6 | **Data Agent**, **Run again** | Ends with "Panel is model-ready" |
| 7 | Sidebar: **Model-ready panel** | "Model-ready", spend reconciliation Pass, unique keys Pass |
| 8 | Sidebar: **Evaluation** | Recall 100%: every planted problem detected |
| 9 | Sidebar: **Recipe and audit** | Every change listed; try **Undo** on one |

If all nine work, the build is healthy.

**Troubleshooting**

| Symptom | Fix |
|---|---|
| "Backend offline" badge | Terminal 1 stopped. Re-run step 2.6 (activate the venv first). |
| Port 8000 already in use | `python -m uvicorn mmx.main:app --reload --port 8001` and change the port in `frontend/vite.config.ts` |
| Blank page | Check terminal 2 for errors; run `npm install` again |
| `ModuleNotFoundError: mmx` | You are not inside `backend`, or the venv is not active |

---

## Part 5. Switch on an LLM (optional)

Edit `backend/.env` (VS Code: open the file in the Explorer).

**Groq (Llama):**
```
MMX_LLM_PROVIDER=groq
MMX_GROQ_API_KEY=gsk_your_key_here
MMX_LLM_MODEL=
```
Get a key at https://console.groq.com, under API Keys. Check your free-tier limits on the console's Limits page: they differ per model and change over time. Leave `MMX_LLM_MODEL` empty for the default, or set any model your account lists.

**Other providers**, same pattern:
```
MMX_LLM_PROVIDER=openai       # with MMX_OPENAI_API_KEY=...
MMX_LLM_PROVIDER=anthropic    # with MMX_ANTHROPIC_API_KEY=...
MMX_LLM_PROVIDER=ollama       # local model, nothing leaves the laptop
MMX_OLLAMA_BASE_URL=http://localhost:11434
```

**A fallback provider** is tried automatically if the first fails:
```
MMX_LLM_FALLBACK_PROVIDER=ollama
```

**Corporate proxy and SSL errors when calling the LLM:** point to your company CA certificate (preferred):
```
MMX_LLM_CA_BUNDLE=C:\path\to\company-ca.pem
```
Only as a last resort, and never in production: `MMX_LLM_VERIFY_SSL=false`.

Save `.env`. The backend reloads automatically (if not, stop it with Ctrl+C and start it again). In the app, go to **Settings > Test connection**. You should see "Connected: groq/... in N ms".

What the LLM receives is shown in **Recipe and audit > LLM calls**: issue summaries and fix options only, never data rows.

---

## Part 5b. Fit the model

1. Get a run to **Panel is model-ready** (Part 4, steps 2 to 7).
2. Sidebar → **Model** → **Run live · quick**. The fit runs in a separate process; the table shows its phase.
3. When it completes: **Make active**, then **Results and ROI**.

Timing on a laptop: the first fit compiles the model (several minutes); after that a quick or validation fit takes about 12 to 20 minutes and a full fit about an hour. While sampling, the Model page shows draws done and divergences; a fit that stops drawing for 15 minutes is flagged as stalled and can be stopped. A harmless "PyTensor installed via pip / BLAS" warning may appear in the backend log.

## Part 5c. Agents, scenarios and insights

With an active model:

1. **Model** page → **Model Agent** → *Start*: one change at a time, refit, kept only if the locked scorecard improves.
2. **Model** page → **Calibration**: enter a lift study, *Check study*, approve the exact prior, *Refit*.
3. **Results and ROI**: Shapley decomposition, platform reconciliation, recommended tests, change log, JSON downloads.
4. **Scenario planner**: optimizer and goal-seek (works with the LLM off); the Scenario Agent box needs an LLM.
5. **Insights**: free-text questions need an LLM; the question menu works without one. Concept questions ("what is ROI?") are answered from the Methodology and cite it.
6. **Methodology** (sidebar): definitions, formulas, method logic and how to operate each page.

## Part 6. Command line (Manual mode)

With the venv active, inside `backend`:

```powershell
python -m mmx.cli synth --seed 42        # prints a run id
python -m mmx.cli issues <run_id>
python -m mmx.cli agent <run_id>
python -m mmx.cli panel <run_id>
python -m mmx.cli eval <run_id>
```

These call exactly the same functions as the UI and the agents.

---

## Part 7. Save it to GitHub

### 7.1 Create an empty repository on GitHub

1. Go to https://github.com and sign in.
2. Click **+** (top right), then **New repository**.
3. Repository name: `mmx-agents`. Choose Private or Public.
4. **Do not** tick "Add a README", ".gitignore" or "license" (the project already has them).
5. Click **Create repository**. Keep the page open; it shows your repository URL.

### 7.2 Push from VS Code's terminal

Open a terminal in the `mmx-agents` folder (the top folder, not `backend`). If the backend or frontend is running there, open a new terminal with **+**.

```powershell
git init
git add .
git status
```

Check the `git status` list: it must **not** include `.env`, `.venv`, `node_modules` or `backend/data`. The `.gitignore` excludes them. If you see `.env`, stop and do not commit.

```powershell
git commit -m "MMX Agents: agent-assisted Media ROI workbench"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/mmx-agents.git
git push -u origin main
```

The first push opens a browser window to sign in to GitHub. Approve it.

**If you use SSH and port 22 is blocked on your network** (common on corporate networks), use GitHub's SSH-over-443 endpoint:
```powershell
git remote set-url origin ssh://git@ssh.github.com:443/YOUR-USERNAME/mmx-agents.git
git push -u origin main
```

Refresh the GitHub page: your files and README appear.

### 7.3 Later changes

```powershell
git add .
git commit -m "Describe what changed"
git push
```

Tip: tag the version you demo, so you can always get back to it:
```powershell
git tag v1.0.0
git push --tags
```

---

## Part 8. Everyday use

Each time you come back:

1. VS Code: open the `mmx-agents` folder.
2. Terminal 1: `cd backend`, activate the venv (2.2), start the backend (2.6).
3. Terminal 2: `cd frontend`, then `npm run dev`.
4. Open http://localhost:5173.

Or use the helper scripts from the top folder: `scripts\run_backend.ps1` and `scripts\run_frontend.ps1` (macOS/Linux: the `.sh` versions).

## Updating API types after a backend change

When you change a Pydantic contract in `backend/mmx/contracts`, regenerate the frontend types so they can never drift:

```powershell
python scripts/export_openapi.py
cd frontend
npm run gen:types
npm run typecheck
```
