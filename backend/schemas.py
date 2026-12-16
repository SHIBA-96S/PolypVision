from typing import Any, Dict, List
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    device: str
    available_models: List[str]


class AboutResponse(BaseModel):
    title: str
    project_goal: str
    methodology: str
    models: Dict[str, Any]
    metrics: Dict[str, str]
    disclaimer: str


class PredictResponse(BaseModel):
    success: bool
    model_name: str
    inference_time_ms: float
    input_size: List[int]
    mask_base64: str
    overlay_base64: str
    polyp_detected: bool
    polyp_pixel_count: int
    polyp_area_percentage: float
    disclaimer: str
