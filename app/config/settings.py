from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Universal Open-Vocabulary Vision Agent"
    agent_name: str = "vision-agent"
    agent_version: str = "2.0.0"
    cors_allow_origins: str = (
        "http://localhost:5500,http://127.0.0.1:5500,"
        "http://localhost:8000,http://127.0.0.1:8000"
    )
    preload_models_on_startup: bool = False
    rate_limit_per_minute: int = 120
    max_concurrent_inferences: int = 2
    max_concurrent_ws_streams: int = 8
    inference_queue_timeout_seconds: float = 30.0
    device: str = "auto"
    torch_dtype: str = "auto"
    florence_model_id: str = "microsoft/Florence-2-base-ft"
    florence_tasks: str = "od"
    florence_max_new_tokens: int = 96
    grounding_model_id: str = "IDEA-Research/grounding-dino-tiny"
    enable_florence: bool = True
    enable_grounding_dino: bool = True
    enable_rt_detr: bool = True
    rt_detr_model_id: str = "PekingU/rtdetr_r50vd"
    enable_tiling: bool = True
    enable_tta: bool = False
    tile_overlap: float = 0.20
    enable_zoom_verify: bool = True
    zoom_conf_threshold: float = 0.36
    max_zoom_crops: int = 2
    grounding_dino_temperature: float = 1.0
    rt_detr_temperature: float = 1.0
    live_confirm_hits: int = 2
    live_confirm_min_conf: float = 0.55
    enable_torch_compile: bool = False
    balanced_box_threshold: float = 0.35
    comprehensive_box_threshold: float = 0.30
    high_recall_box_threshold: float = 0.18
    text_threshold: float = 0.30
    high_recall_text_threshold: float = 0.16
    min_confidence_threshold: float = 0.30
    class_thresholds_json: str = ""
    nms_iou_threshold: float = 0.50
    cross_label_iou_threshold: float = 0.85
    live_fb_max_error: float = 2.0
    live_track_max_frames: int = 120
    live_track_ttl_seconds: float = 25.0
    live_open_fast_on_cpu: bool = True
    live_motion_gate_threshold: float = 2.5
    live_motion_max_skip_seconds: float = 5.0
    live_memory_ttl_seconds: float = 120.0
    max_candidates: int = 25
    max_detections: int = 200
    max_image_size: int = 15 * 1024 * 1024
    max_image_pixels: int = 40_000_000
    inference_max_side: int = 640
    trusted_proxy_ips: str = ""
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
