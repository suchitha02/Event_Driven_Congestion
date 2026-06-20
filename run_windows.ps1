# run_windows.ps1 — Windows PowerShell run script for ASTRAM
# Run from project root: .\run_windows.ps1

Write-Host "=====================================" -ForegroundColor Green
Write-Host "  ASTRAM — Starting up" -ForegroundColor Green
Write-Host "=====================================" -ForegroundColor Green

# 1. Install dependencies
Write-Host "`n[1/4] Installing Python dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt --only-binary=:all: -q
if ($LASTEXITCODE -ne 0) {
    Write-Host "Trying without --only-binary flag for remaining packages..." -ForegroundColor Yellow
    pip install -r requirements.txt -q
}

# 2. Check data
if (-Not (Test-Path "data\events.csv")) {
    Write-Host "`n[2/4] Preparing data..." -ForegroundColor Yellow
    python prepare_data.py
} else {
    Write-Host "`n[2/4] data\events.csv found — skipping copy." -ForegroundColor Yellow
}

# 3. Train models
Write-Host "`n[3/4] Training ML models..." -ForegroundColor Yellow
python models\train_forecast_model.py

Write-Host "`n      Running post-event learning pipeline..." -ForegroundColor Yellow
python models\post_event_learning.py --data data\events.csv

# 4. Start API
Write-Host "`n[4/4] Starting FastAPI server on http://localhost:8000" -ForegroundColor Yellow
Write-Host "      Swagger docs: http://localhost:8000/docs`n" -ForegroundColor Cyan
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
