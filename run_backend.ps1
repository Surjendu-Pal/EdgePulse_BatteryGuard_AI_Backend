Write-Host "Starting EdgePulse BatteryGuard AI Backend..." -ForegroundColor Cyan
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
