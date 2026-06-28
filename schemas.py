from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class BatteryCellReading(BaseModel):
    """Input from dashboard, simulator, ESP32, or Raspberry Pi gateway.

    Minimum for raw sensor demo:
    - cell_id
    - voltage
    - current
    - temperature
    - soc

    Advanced fields are optional. Backend can estimate/fill them.
    """

    cell_id: int = Field(..., ge=1, le=256, description="Battery cell number")
    voltage: float = Field(..., description="Cell voltage in volts")
    current: float = Field(..., description="Pack or cell current in amps")
    temperature: float = Field(..., description="Cell temperature in Celsius")
    soc: float = Field(..., ge=0, le=100, description="State of charge percentage")

    charge_rate_c: Optional[float] = Field(None, description="Approx C-rate. If missing, backend estimates abs(current)/50")
    internal_resistance_proxy: Optional[float] = Field(None, description="Proxy for internal resistance/degradation")
    temp_rise_rate: Optional[float] = Field(None, description="Temperature rise rate per time step")
    voltage_delta_from_pack_avg: Optional[float] = Field(None, description="Cell voltage minus pack average voltage")
    temp_delta_from_pack_avg: Optional[float] = Field(None, description="Cell temperature minus pack average temperature")
    cell_imbalance_score: Optional[float] = Field(None, description="Calculated imbalance score")


class PredictPackRequest(BaseModel):
    readings: List[BatteryCellReading]


class SensorPacket(BaseModel):
    """Optional ESP32-friendly packet format.

    This keeps the payload simple for hardware demos.
    """

    cell_id: int
    voltage: float
    current: float
    temperature: float
    soc: float = 70.0


class ApiResponse(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
