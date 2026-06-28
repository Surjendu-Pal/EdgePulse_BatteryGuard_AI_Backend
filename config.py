from pathlib import Path

PROJECT_NAME = "EdgePulse BatteryGuard AI"
PROJECT_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "battery_anomaly_pipeline.pkl"
MODEL_REPORT_PATH = BASE_DIR / "models" / "model_report.json"

# Risk threshold tuning for IsolationForest decision_function.
# Lower score = more anomalous.
CRITICAL_SCORE_THRESHOLD = -0.08
WARNING_SCORE_THRESHOLD = 0.02

# Demo pack size for dashboard simulation
DEFAULT_PACK_CELLS = 12
