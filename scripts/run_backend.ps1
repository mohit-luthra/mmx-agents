# Windows PowerShell: start the backend (run from the repository root)
Set-Location "$PSScriptRoot\..\backend"
.\.venv\Scripts\Activate.ps1
python -m uvicorn mmx.main:app --reload --port 8000
