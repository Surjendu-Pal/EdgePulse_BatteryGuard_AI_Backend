import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from config import (
    MODEL_PATH,
    MODEL_REPORT_PATH,
    PROJECT_NAME,
    PROJECT_VERSION,
    CRITICAL_SCORE_THRESHOLD,
    WARNING_SCORE_THRESHOLD,
)


class BatteryModelService:
    def __init__(self):
        self.model_path = Path(MODEL_PATH)
        self.report_path = Path(MODEL_REPORT_PATH)
        self.bundle: Dict[str, Any] = {}
        self.pipeline = None
        self.feature_cols: List[str] = []
        self.model_report: Dict[str, Any] = {}
        self.load_model()

    def load_model(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.bundle = joblib.load(self.model_path)
        self.pipeline = self.bundle["pipeline"]
        self.feature_cols = self.bundle.get("feature_cols", [])

        if not self.feature_cols:
            raise ValueError("feature_cols missing inside model bundle")

        if self.report_path.exists():
            with open(self.report_path, "r", encoding="utf-8") as f:
                self.model_report = json.load(f)

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _safe_round(value: Any, digits: int = 4) -> float:
        try:
            return round(float(value), digits)
        except Exception:
            return 0.0

    def prepare_features(self, reading: Dict[str, Any], pack_avg: Dict[str, float] | None = None) -> Dict[str, float]:
        """Convert raw or full reading into the exact feature columns required by the model."""

        voltage = float(reading.get("voltage"))
        current = float(reading.get("current"))
        temperature = float(reading.get("temperature"))
        soc = float(reading.get("soc"))

        charge_rate_c = reading.get("charge_rate_c")
        if charge_rate_c is None:
            # Hackathon approximation: 50Ah equivalent pack/cell basis.
            charge_rate_c = abs(current) / 50.0

        internal_resistance_proxy = reading.get("internal_resistance_proxy")
        if internal_resistance_proxy is None:
            # Approximation for hardware demo when real impedance is unavailable.
            internal_resistance_proxy = (temperature / max(abs(current), 1.0)) * 0.015

        temp_rise_rate = reading.get("temp_rise_rate")
        if temp_rise_rate is None:
            # Default normal rise-rate assumption for raw sensor packets.
            temp_rise_rate = 0.015

        voltage_delta = reading.get("voltage_delta_from_pack_avg")
        temp_delta = reading.get("temp_delta_from_pack_avg")

        if pack_avg:
            voltage_delta = voltage - float(pack_avg.get("voltage", voltage))
            temp_delta = temperature - float(pack_avg.get("temperature", temperature))
        else:
            if voltage_delta is None:
                voltage_delta = 0.0
            if temp_delta is None:
                temp_delta = 0.0

        cell_imbalance_score = reading.get("cell_imbalance_score")
        if cell_imbalance_score is None:
            cell_imbalance_score = abs(float(voltage_delta)) * 100.0 + abs(float(temp_delta)) * 0.8

        feature_map = {
            "voltage": voltage,
            "current": current,
            "temperature": temperature,
            "soc": soc,
            "charge_rate_c": float(charge_rate_c),
            "internal_resistance_proxy": float(internal_resistance_proxy),
            "temp_rise_rate": float(temp_rise_rate),
            "voltage_delta_from_pack_avg": float(voltage_delta),
            "temp_delta_from_pack_avg": float(temp_delta),
            "cell_imbalance_score": float(cell_imbalance_score),
        }

        return {col: self._safe_round(feature_map[col], 6) for col in self.feature_cols}

    def risk_from_score(self, score: float) -> Tuple[str, int, str]:
        if score < CRITICAL_SCORE_THRESHOLD:
            return "CRITICAL", 3, "#ef4444"
        if score < WARNING_SCORE_THRESHOLD:
            return "WARNING", 2, "#f59e0b"
        return "NORMAL", 1, "#22c55e"

    def status_from_prediction(self, raw_prediction: int) -> str:
        return "ANOMALY" if int(raw_prediction) == -1 else "NORMAL"

    def battery_health_score(self, score: float, risk_level: str) -> float:
        # Maps IsolationForest decision score to UI-friendly 0-100 health.
        health = (score + 0.15) * 350.0
        if risk_level == "CRITICAL":
            health = min(health, 35.0)
        elif risk_level == "WARNING":
            health = min(max(health, 36.0), 75.0)
        else:
            health = max(health, 76.0)
        return round(float(max(0, min(100, health))), 2)

    def confidence_score(self, score: float, risk_level: str) -> float:
        # Simple display confidence, not certified probability.
        if risk_level == "CRITICAL":
            conf = 88 + min(11, abs(score - CRITICAL_SCORE_THRESHOLD) * 70)
        elif risk_level == "WARNING":
            conf = 72 + min(16, abs(score - WARNING_SCORE_THRESHOLD) * 60)
        else:
            conf = 78 + min(17, abs(score - WARNING_SCORE_THRESHOLD) * 40)
        return round(float(max(50, min(99, conf))), 2)

    def explanation(self, reading: Dict[str, Any], risk_level: str) -> List[Dict[str, str]]:
        reasons: List[Dict[str, str]] = []

        voltage = float(reading.get("voltage", 0))
        temperature = float(reading.get("temperature", 0))
        voltage_delta = float(reading.get("voltage_delta_from_pack_avg", 0))
        temp_delta = float(reading.get("temp_delta_from_pack_avg", 0))
        internal_resistance = float(reading.get("internal_resistance_proxy", 0))
        temp_rise_rate = float(reading.get("temp_rise_rate", 0))
        imbalance = float(reading.get("cell_imbalance_score", 0))

        if temperature >= 50:
            reasons.append({"type": "thermal", "severity": "high", "message": "Cell temperature is very high compared with normal operation."})
        elif temperature >= 42:
            reasons.append({"type": "thermal", "severity": "medium", "message": "Cell temperature is rising above the expected safe pattern."})

        if voltage <= 3.50:
            reasons.append({"type": "voltage", "severity": "high", "message": "Cell voltage is low, which may indicate imbalance or degradation."})
        elif voltage <= 3.60:
            reasons.append({"type": "voltage", "severity": "medium", "message": "Cell voltage is slightly lower than expected."})

        if abs(voltage_delta) >= 0.08:
            reasons.append({"type": "imbalance", "severity": "high", "message": "Voltage imbalance detected compared with pack average."})

        if temp_delta >= 5:
            reasons.append({"type": "thermal_imbalance", "severity": "high", "message": "This cell is significantly hotter than neighboring cells."})

        if internal_resistance >= 0.045:
            reasons.append({"type": "degradation", "severity": "high", "message": "Internal-resistance proxy is high, suggesting possible cell aging or degradation."})

        if temp_rise_rate >= 0.10:
            reasons.append({"type": "trend", "severity": "high", "message": "Temperature rise rate is abnormal, indicating early thermal risk."})

        if imbalance >= 10:
            reasons.append({"type": "pack_balance", "severity": "medium", "message": "Cell imbalance score is high compared with normal battery behavior."})

        if not reasons:
            if risk_level == "NORMAL":
                reasons.append({"type": "normal", "severity": "low", "message": "Battery-cell pattern is close to the learned normal behavior."})
            else:
                reasons.append({"type": "model", "severity": "medium", "message": "Model detected an unusual combination of battery features."})

        return reasons

    def suggested_action(self, risk_level: str) -> str:
        if risk_level == "CRITICAL":
            return "Trigger local safety alert, reduce load, stop high-current operation, and inspect the cell immediately."
        if risk_level == "WARNING":
            return "Monitor the trend, reduce stress if possible, and schedule preventive inspection or balancing."
        return "Continue normal operation and keep logging battery data."

    def dashboard_card(self, cell_id: int, risk_level: str, health_score: float, reading: Dict[str, Any]) -> Dict[str, Any]:
        _, severity_rank, color = self.risk_from_score(0.0)
        if risk_level == "CRITICAL":
            severity_rank, color = 3, "#ef4444"
        elif risk_level == "WARNING":
            severity_rank, color = 2, "#f59e0b"
        else:
            severity_rank, color = 1, "#22c55e"

        return {
            "cell_id": cell_id,
            "title": f"Cell {cell_id}",
            "status_badge": risk_level,
            "color": color,
            "severity_rank": severity_rank,
            "health_score": health_score,
            "voltage": self._safe_round(reading.get("voltage"), 3),
            "temperature": self._safe_round(reading.get("temperature"), 2),
            "soc": self._safe_round(reading.get("soc"), 2),
        }

    def predict_one(self, reading: Dict[str, Any], pack_avg: Dict[str, float] | None = None) -> Dict[str, Any]:
        full_features = self.prepare_features(reading, pack_avg=pack_avg)
        row = pd.DataFrame([full_features])[self.feature_cols]

        raw_prediction = int(self.pipeline.predict(row)[0])
        score = float(self.pipeline.decision_function(row)[0])
        status = self.status_from_prediction(raw_prediction)
        risk_level, severity_rank, color = self.risk_from_score(score)
        health = self.battery_health_score(score, risk_level)
        confidence = self.confidence_score(score, risk_level)

        cell_id = int(reading.get("cell_id", 0))
        enriched_input = {**reading, **full_features, "cell_id": cell_id}

        return {
            "request_id": str(uuid.uuid4()),
            "timestamp": self.now_iso(),
            "project": PROJECT_NAME,
            "model_version": PROJECT_VERSION,
            "cell_id": cell_id,
            "input": {
                "cell_id": cell_id,
                **{k: self._safe_round(v, 6) for k, v in full_features.items()},
            },
            "prediction": {
                "status": status,
                "risk_level": risk_level,
                "severity_rank": severity_rank,
                "color": color,
                "raw_model_output": raw_prediction,
                "anomaly_score": round(score, 6),
                "confidence_score": confidence,
                "battery_health_score": health,
                "is_safe_to_continue": risk_level == "NORMAL",
            },
            "explanation": self.explanation(enriched_input, risk_level),
            "suggested_action": self.suggested_action(risk_level),
            "dashboard_card": self.dashboard_card(cell_id, risk_level, health, enriched_input),
        }

    def predict_pack(self, readings: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not readings:
            raise ValueError("readings list cannot be empty")

        voltage_avg = float(np.mean([float(r["voltage"]) for r in readings]))
        temp_avg = float(np.mean([float(r["temperature"]) for r in readings]))

        # If frontend/simulator already sends model-ready derived fields, keep them.
        # If raw ESP32-style pack data is sent, compute pack deltas automatically.
        all_have_derived = all(
            r.get("voltage_delta_from_pack_avg") is not None
            and r.get("temp_delta_from_pack_avg") is not None
            and r.get("cell_imbalance_score") is not None
            for r in readings
        )
        pack_avg = None if all_have_derived else {"voltage": voltage_avg, "temperature": temp_avg}

        cell_results = [self.predict_one(r, pack_avg=pack_avg) for r in readings]
        cards = [r["dashboard_card"] for r in cell_results]

        critical_cells = [r["cell_id"] for r in cell_results if r["prediction"]["risk_level"] == "CRITICAL"]
        warning_cells = [r["cell_id"] for r in cell_results if r["prediction"]["risk_level"] == "WARNING"]
        normal_cells = [r["cell_id"] for r in cell_results if r["prediction"]["risk_level"] == "NORMAL"]

        if critical_cells:
            pack_status = "CRITICAL"
            pack_color = "#ef4444"
            alert_title = "Critical battery anomaly detected"
        elif warning_cells:
            pack_status = "WARNING"
            pack_color = "#f59e0b"
            alert_title = "Battery warning detected"
        else:
            pack_status = "NORMAL"
            pack_color = "#22c55e"
            alert_title = "Battery pack normal"

        health_scores = [r["prediction"]["battery_health_score"] for r in cell_results]
        pack_health_score = round(float(np.mean(health_scores)), 2)

        hottest_cell = max(cell_results, key=lambda r: r["input"]["temperature"])
        lowest_voltage_cell = min(cell_results, key=lambda r: r["input"]["voltage"])
        highest_risk_cell = max(cell_results, key=lambda r: r["prediction"]["severity_rank"])

        return {
            "request_id": str(uuid.uuid4()),
            "timestamp": self.now_iso(),
            "project": PROJECT_NAME,
            "model_version": PROJECT_VERSION,
            "pack_summary": {
                "pack_status": pack_status,
                "pack_color": pack_color,
                "pack_health_score": pack_health_score,
                "total_cells": len(readings),
                "normal_count": len(normal_cells),
                "warning_count": len(warning_cells),
                "critical_count": len(critical_cells),
                "critical_cells": critical_cells,
                "warning_cells": warning_cells,
                "normal_cells": normal_cells,
                "alert_title": alert_title,
                "recommended_action": self.suggested_action(pack_status),
            },
            "pack_metrics": {
                "average_voltage": round(voltage_avg, 4),
                "average_temperature": round(temp_avg, 3),
                "estimated_pack_voltage": round(sum([float(r["voltage"]) for r in readings]), 3),
                "hottest_cell_id": hottest_cell["cell_id"],
                "hottest_cell_temperature": hottest_cell["input"]["temperature"],
                "lowest_voltage_cell_id": lowest_voltage_cell["cell_id"],
                "lowest_cell_voltage": lowest_voltage_cell["input"]["voltage"],
                "highest_risk_cell_id": highest_risk_cell["cell_id"],
            },
            "dashboard": {
                "cards": cards,
                "temperature_chart": [
                    {"cell_id": r["cell_id"], "temperature": r["input"]["temperature"]} for r in cell_results
                ],
                "voltage_chart": [
                    {"cell_id": r["cell_id"], "voltage": r["input"]["voltage"]} for r in cell_results
                ],
                "alerts": [
                    {
                        "cell_id": r["cell_id"],
                        "risk_level": r["prediction"]["risk_level"],
                        "message": r["suggested_action"],
                        "color": r["prediction"]["color"],
                    }
                    for r in cell_results
                    if r["prediction"]["risk_level"] in ["WARNING", "CRITICAL"]
                ],
            },
            "cell_results": cell_results,
        }

    def model_info(self) -> Dict[str, Any]:
        return {
            "project": PROJECT_NAME,
            "version": PROJECT_VERSION,
            "model_loaded": self.pipeline is not None,
            "model_type": self.bundle.get("model_type", "unknown"),
            "feature_columns": self.feature_cols,
            "model_path": str(self.model_path),
            "training_report": self.model_report,
        }
