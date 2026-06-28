# EdgePulse BatteryGuard AI — Ready Backend

FastAPI backend for **EdgePulse BatteryGuard AI**, an Edge AI-driven EV battery pack anomaly detection system for Tata Technologies InnoVent-27 Hackathon.

This backend is already integrated with the trained model file:

```text
models/battery_anomaly_pipeline.pkl
```

## What this backend does

- Loads the trained AI model automatically
- Predicts single battery-cell risk
- Predicts full 12-cell battery-pack risk
- Returns React-dashboard-ready JSON
- Provides simulation endpoint for demo without hardware
- Supports ESP32-friendly raw sensor input
- Includes CORS for React/Vite frontend

## Folder Structure

```text
EdgePulse_Backend_Ready/
├── app.py
├── config.py
├── model_service.py
├── schemas.py
├── requirements.txt
├── run_backend.bat
├── run_backend.ps1
├── sample_requests.json
├── frontend_contract.json
├── models/
│   ├── battery_anomaly_pipeline.pkl
│   └── model_report.json
└── docs/
    └── cell_temperature_trend.png
```

## Install and Run

### Windows PowerShell

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

Or simply double-click:

```text
run_backend.bat
```

## API Endpoints

| Method | Endpoint | Use |
|---|---|---|
| GET | `/` | Backend information |
| GET | `/health` | Check backend and model status |
| GET | `/model/info` | Model metadata and training report |
| POST | `/predict` | Predict one battery cell |
| POST | `/predict-pack` | Predict full battery pack |
| POST | `/sensor/predict` | ESP32-friendly raw sensor input |
| GET | `/simulate/pack?mode=critical&cells=12` | Ready dashboard demo data |
| GET | `/frontend/contract` | React frontend JSON contract |

## Recommended React Dashboard Endpoint

For first dashboard build, use:

```text
GET http://127.0.0.1:8000/simulate/pack?mode=critical&cells=12
```

This returns everything needed for the dashboard:

```text
pack summary
cell cards
temperature chart
voltage chart
alerts
cell results
AI explanations
```

## Single Cell Request

```json
{
  "cell_id": 7,
  "voltage": 3.48,
  "current": 32.5,
  "temperature": 52.6,
  "soc": 61.2,
  "charge_rate_c": 0.65,
  "internal_resistance_proxy": 0.064,
  "temp_rise_rate": 0.21,
  "voltage_delta_from_pack_avg": -0.18,
  "temp_delta_from_pack_avg": 9.4,
  "cell_imbalance_score": 25.52
}
```

## Single Cell JSON Response Shape

```json
{
  "success": true,
  "message": "Prediction complete",
  "data": {
    "request_id": "uuid",
    "timestamp": "2026-06-28T09:11:45Z",
    "project": "EdgePulse BatteryGuard AI",
    "model_version": "1.0.0",
    "cell_id": 7,
    "input": {
      "cell_id": 7,
      "voltage": 3.48,
      "current": 32.5,
      "temperature": 52.6,
      "soc": 61.2,
      "charge_rate_c": 0.65,
      "internal_resistance_proxy": 0.064,
      "temp_rise_rate": 0.21,
      "voltage_delta_from_pack_avg": -0.18,
      "temp_delta_from_pack_avg": 9.4,
      "cell_imbalance_score": 25.52
    },
    "prediction": {
      "status": "ANOMALY",
      "risk_level": "CRITICAL",
      "severity_rank": 3,
      "color": "#ef4444",
      "raw_model_output": -1,
      "anomaly_score": -0.172954,
      "confidence_score": 94.51,
      "battery_health_score": 0.0,
      "is_safe_to_continue": false
    },
    "explanation": [
      {
        "type": "thermal",
        "severity": "high",
        "message": "Cell temperature is very high compared with normal operation."
      }
    ],
    "suggested_action": "Trigger local safety alert, reduce load, stop high-current operation, and inspect the cell immediately.",
    "dashboard_card": {
      "cell_id": 7,
      "title": "Cell 7",
      "status_badge": "CRITICAL",
      "color": "#ef4444",
      "severity_rank": 3,
      "health_score": 0.0,
      "voltage": 3.48,
      "temperature": 52.6,
      "soc": 61.2
    }
  }
}
```

## Pack JSON Response Fields for React

For the dashboard, use these paths:

```text
Pack status:          data.pack_summary.pack_status
Pack health score:    data.pack_summary.pack_health_score
Critical cells:       data.pack_summary.critical_cells
Warning cells:        data.pack_summary.warning_cells
Cell cards:           data.dashboard.cards
Temperature chart:    data.dashboard.temperature_chart
Voltage chart:        data.dashboard.voltage_chart
Alerts:               data.dashboard.alerts
Cell details:         data.cell_results
```

## ESP32 Raw Sensor Input

Endpoint:

```text
POST /sensor/predict
```

Payload:

```json
{
  "cell_id": 7,
  "voltage": 3.48,
  "current": 32.5,
  "temperature": 52.6,
  "soc": 61.2
}
```

The backend automatically estimates missing ML features for simple sensor demos.

## Important Note

This backend is hackathon-ready and demo-ready. The current AI model was trained on synthetic EV battery-cell data. For real commercial EV deployment, use real BMS data, proper safety validation, and automotive-grade certification.
