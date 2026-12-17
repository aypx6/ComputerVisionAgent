from typing import Any, Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Point2D(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class SpatialIndicator(BaseModel):
    normalized_box: BoundingBox
    center: Point2D
    horizontal_position: str
    vertical_position: str
    direction: str
    area_ratio: float = Field(ge=0, le=1)


class Detection(BaseModel):
    class_id: int = -1
    label: str
    description: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=1)
    bounding_box: BoundingBox
    source: str = "open_vocabulary"
    localized: Optional[bool] = None
    tracking_id: Optional[int] = None
    is_target_match: Optional[bool] = None
    matched_target: Optional[str] = None
    spatial: Optional[SpatialIndicator] = None
    verified_by_zoom: Optional[bool] = None


class TargetMatchSummary(BaseModel):
    target: str
    found: bool
    count: int = 0
    best_confidence: Optional[float] = Field(default=None, ge=0, le=1)
    best_bounding_box: Optional[BoundingBox] = None
    best_spatial: Optional[SpatialIndicator] = None


class SceneSummary(BaseModel):
    total_objects: int
    objects: list[str]
    description: str


class VisionResponse(BaseModel):
    success: bool
    inference_mode: str
    tracking_mode: Optional[str] = None
    models_used: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    found: Optional[bool] = None
    target_results: list[TargetMatchSummary] = Field(default_factory=list)
    detections: list[Detection]
    scene: SceneSummary
    scene_memory: Optional[list[dict]] = None
    warnings: list[str] = Field(default_factory=list)
    image_info: Optional[dict] = None
    timings_ms: Optional[dict[str, float]] = None
    compute: Optional[dict[str, Any]] = None


class WarmupResponse(BaseModel):
    success: bool = True
    agent_name: str
    models_loaded: bool
    device: str
    dtype: str
    warnings: list[str] = Field(default_factory=list)
