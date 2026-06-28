from typing import List, Literal
import random

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from config import PROJECT_NAME, PROJECT_VERSION, DEFAULT_PACK_CELLS
from schemas import BatteryCellReading, PredictPackRequest, SensorPacket
from model_service import BatteryModelService

app = FastAPI(
    title=PROJECT_NAME,
    version=PROJECT_VERSION,
    description="Ready backend API for Edge AI EV battery anomaly detection dashboard.",
)

# CORS enabled for React/Vite dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_service = BatteryModelService()


@app.get("/")
def root():
    return {
        "success": True,
        "project": PROJECT_NAME,
        "version": PROJECT_VERSION,
        "message": "EdgePulse BatteryGuard AI backend is running.",
        "docs": "/docs",
        "endpoints": {
            "health": "GET /health",
            "model_info": "GET /model/info",
            "single_cell_prediction": "POST /predict",
            "battery_pack_prediction": "POST /predict-pack",
            "esp32_sensor_prediction": "POST /sensor/predict",
            "dashboard_simulation": "GET /simulate/pack",
            "json_contract": "GET /frontend/contract",
        },
    }


@app.get("/health")
def health():
    return {
        "success": True,
        "service": PROJECT_NAME,
        "status": "healthy",
        "model_loaded": model_service.pipeline is not None,
        "feature_count": len(model_service.feature_cols),
    }


@app.get("/model/info")
def model_info():
    return {
        "success": True,
        "data": model_service.model_info(),
    }


@app.post("/predict")
def predict_cell(reading: BatteryCellReading):
    """Predict one battery cell.

    Use this endpoint for a cell card or manual test from React dashboard.
    """
    try:
        result = model_service.predict_one(reading.dict())
        return {"success": True, "message": "Prediction complete", "data": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/predict-pack")
def predict_pack(request: PredictPackRequest):
    """Predict full battery pack.

    Use this endpoint for dashboard grid, charts, pack health, and alert panel.
    """
    try:
        readings = [r.dict() for r in request.readings]
        result = model_service.predict_pack(readings)
        return {"success": True, "message": "Pack prediction complete", "data": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/sensor/predict")
def predict_from_sensor(packet: SensorPacket):
    """ESP32-friendly simple sensor endpoint.

    Send only raw sensor values. Backend estimates missing ML features.
    """
    try:
        result = model_service.predict_one(packet.dict())
        return {"success": True, "message": "Sensor prediction complete", "data": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def make_demo_pack(mode: str = "critical", cells: int = DEFAULT_PACK_CELLS) -> List[dict]:
    """Create dashboard demo data without hardware."""
    readings = []
    base_current = 28.0
    base_soc = 72.0

    for cell_id in range(1, cells + 1):
        voltage = round(random.uniform(3.72, 3.92), 3)
        temperature = round(random.uniform(31.0, 37.5), 2)
        current = round(random.uniform(base_current - 2, base_current + 2), 2)
        soc = round(random.uniform(base_soc - 4, base_soc + 4), 2)
        temp_rise_rate = round(random.uniform(0.010, 0.025), 4)
        internal_resistance_proxy = round(random.uniform(0.014, 0.025), 5)

        if mode == "warning" and cell_id == 7:
            voltage = 3.58
            temperature = 43.5
            temp_rise_rate = 0.075
            internal_resistance_proxy = 0.039

        if mode == "critical" and cell_id == 7:
            voltage = 3.48
            temperature = 52.6
            current = 32.5
            soc = 61.2
            temp_rise_rate = 0.21
            internal_resistance_proxy = 0.064

        # For clean hackathon dashboard demo, send derived features directly.
        voltage_delta = 0.01
        temp_delta = 0.4
        cell_imbalance_score = 1.3

        if mode == "warning" and cell_id == 7:
            voltage_delta = -0.10
            temp_delta = 5.8
            cell_imbalance_score = 14.64

        if mode == "critical" and cell_id == 7:
            voltage_delta = -0.18
            temp_delta = 9.4
            cell_imbalance_score = 25.52

        readings.append({
            "cell_id": cell_id,
            "voltage": voltage,
            "current": current,
            "temperature": temperature,
            "soc": soc,
            "charge_rate_c": round(abs(current) / 50, 4),
            "internal_resistance_proxy": internal_resistance_proxy,
            "temp_rise_rate": temp_rise_rate,
            "voltage_delta_from_pack_avg": voltage_delta,
            "temp_delta_from_pack_avg": temp_delta,
            "cell_imbalance_score": cell_imbalance_score,
        })

    return readings


@app.get("/simulate/pack")
def simulate_pack(
    mode: Literal["normal", "warning", "critical"] = Query("critical"),
    cells: int = Query(DEFAULT_PACK_CELLS, ge=4, le=24),
):
    """Generate complete dashboard response for React without hardware."""
    try:
        readings = make_demo_pack(mode=mode, cells=cells)
        result = model_service.predict_pack(readings)
        return {
            "success": True,
            "message": f"Demo pack simulation complete: {mode}",
            "input_readings": readings,
            "data": result,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/frontend/contract")
def frontend_contract():
    """JSON contract for React developer."""
    return {
        "success": True,
        "message": "Use this contract to build the React dashboard.",
        "base_url": "http://127.0.0.1:8000",
        "recommended_dashboard_endpoint": "GET /simulate/pack?mode=critical&cells=12 for demo, POST /predict-pack for real data",
        "single_cell_response_path": "response.data",
        "pack_response_path": "response.data",
        "dashboard_fields": {
            "pack_status": "data.pack_summary.pack_status",
            "pack_health_score": "data.pack_summary.pack_health_score",
            "normal_count": "data.pack_summary.normal_count",
            "warning_count": "data.pack_summary.warning_count",
            "critical_count": "data.pack_summary.critical_count",
            "cards": "data.dashboard.cards",
            "temperature_chart": "data.dashboard.temperature_chart",
            "voltage_chart": "data.dashboard.voltage_chart",
            "alerts": "data.dashboard.alerts",
            "cell_results": "data.cell_results",
        },
        "example_single_cell_request": {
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
            "cell_imbalance_score": 25.52,
        },
        "example_pack_request": {
            "readings": make_demo_pack(mode="critical", cells=12)
        },
    }
