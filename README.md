# Computer Vision Agent

An open-vocabulary computer vision microservice built with FastAPI. It detects, localizes, and tracks objects in the background from **live camera streams** (`WS /camera/ws`) or **static images** (`POST /detect`, `POST /detect/annotated`)—supporting open-scene discovery, natural-language prompt localization, small-object tiling, horizontal-flip TTA, Weighted Boxes Fusion, crop-and-zoom verification, and clean **line-and-tag** visual output.

- **Interactive Swagger API docs (when running):** `http://127.0.0.1:8000/docs`

---

## Models & Libraries Used

| Capability                               | Chosen Model / Method                               | License    | Role in Pipeline                                                                                                   |
| :--------------------------------------- | :-------------------------------------------------- | :--------- | :----------------------------------------------------------------------------------------------------------------- |
| **Open Discovery & Captioning**          | `microsoft/Florence-2-base-ft` (~444 MB)            | MIT        | Runs `<OD>` / `<MORE_DETAILED_CAPTION>` / `<DENSE_REGION_CAPTION>` for unprompted scene discovery.                 |
| **Zero-Shot Prompt Localization**        | `IDEA-Research/grounding-dino-tiny` (~658 MB)       | Apache-2.0 | Localizes arbitrary user sentences/lists (`"red coffee mug"`, `"map on a wall"`) with chunked prompts & caching.   |
| **Fast Closed-Set Detection**            | `PekingU/rtdetr_r50vd`                              | Apache-2.0 | High-FPS detector for live open-discovery and matching closed-set targets, falling back to Grounding DINO cleanly. |
| **Live Inter-Frame Tracking**            | **OpenCV Lucas-Kanade Optical Flow + Kalman Filter**| Apache-2.0 | Tracks moving boxes smoothly between background transformer AI refreshes with FB error filtering & motion gating.   |

---

## Component Overview

### 1. API & Guardrails ([`app/main.py`](app/main.py), [`app/api/`](app/api))
- **[`app/main.py`](app/main.py):** Initializes `VisionAgent`, `SlidingWindowRateLimiter`, `InferenceConcurrencyGate`, and `WebSocketStreamLimiter`; supports `PRELOAD_MODELS_ON_STARTUP`, `CORSMiddleware`, `X-Request-ID` tracing, and exposes `/health`, `/ready`, and `/models/status`.
- **[`app/api/dependencies.py`](app/api/dependencies.py):** `acquire_inference_slot` bounds concurrent heavy inferences (`MAX_CONCURRENT_INFERENCES`), failing fast with HTTP `503` + `Retry-After: 1` when saturated.
- **[`app/api/detection.py`](app/api/detection.py):** `POST /detect`, `POST /detect/annotated`, and `POST /warmup` with upload MIME/byte/pixel guards.
- **[`app/api/camera.py`](app/api/camera.py):** `WS /camera/ws` live video stream accepting binary JPEG frames and mid-stream JSON commands (`targets`, `query`, `profile`, `{"action": "memory"}`).

### 2. Core Vision Orchestrator & Services ([`app/agents/`](app/agents), [`app/models/`](app/models), [`app/services/`](app/services))
- **[`app/agents/vision_agent.py`](app/agents/vision_agent.py):** Thread-safe lazy/locked loader and local inference orchestrator with CPU/GPU auto-switching, CUDA OOM CPU recovery, overlapping 2×2 tiling, horizontal-flip TTA, and crop-and-zoom verification.
- **[`app/services/live_tracker.py`](app/services/live_tracker.py):** `OpticalFlowBoxTracker` (`_BoxKalmanFilter` + LK optical flow), Hungarian box association, track confirmation hysteresis, motion-gated AI refresh skipping, and episodic `scene_memory`.
- **[`app/services/targeting.py`](app/services/targeting.py):** Natural-language `parse_targets`, fuzzy `match_target_label`, and 3×3 spatial indicators.
- **[`app/services/detection_merger.py`](app/services/detection_merger.py) & [`app/services/confidence_calibration.py`](app/services/confidence_calibration.py):** Prompt chunking, Weighted Boxes Fusion (WBF), cross-label deduplication, and per-engine confidence calibration.
- **[`app/services/image_preprocessor.py`](app/services/image_preprocessor.py) & [`app/services/visualizer.py`](app/services/visualizer.py):** Decompression-bomb guard (`MAX_IMAGE_PIXELS`), EXIF orientation handling, proportional resize, and OpenCV callout rendering.

### 3. Browser Test UI ([`client/`](client/))
- `index.html`, `image_test.html`, and `camera_test.html` with drag-and-drop image upload, live camera streaming with automatic front-camera mirroring, interactive object selection (`Point →` / `Point All` / `Clear`), and live CPU/GPU status telemetry.

---

## Quick Start

Python **3.10–3.12** recommended. Install PyTorch for your CPU or CUDA GPU first: https://pytorch.org/get-started/locally/

```bash
git clone https://github.com/aypx6/ComputerVisionAgent.git
cd ComputerVisionAgent
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-vision.txt
# Optional for local test suite:
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in your browser (it serves the UI at `/ui/`, or you can open `/ui/image_test.html` or `/ui/camera_test.html` directly).

---

## Endpoint Reference

| Endpoint                 | Purpose                                                                                                   |
| :----------------------- | :-------------------------------------------------------------------------------------------------------- |
| `GET /health`            | Process liveness probe (`200 {"status": "healthy"}`), rate-limit exempt                                   |
| `GET /ready`             | Readiness probe (`200` or `503`); pass `?require_loaded=true` to require loaded weights                   |
| `GET /models/status`     | Hardware (`device`, `dtype`, `gpu_name`), model switches, `models_loaded`, guardrail limits               |
| `POST /warmup`           | Eagerly loads model weights (`_load_models()`) before live traffic arrives                                |
| `POST /detect`           | Core multipart detection (`file`, `profile`, optional `query` / `targets`, `tiling`) -> `VisionResponse`  |
| `POST /detect/annotated` | Returns annotated JPEG image (`image/jpeg`) with line-and-tag callouts                                    |
| `WS /camera/ws`          | Binary JPEG stream + dynamic JSON control (`query`, `targets`, `profile`, `{"action": "memory"}`)         |

---

## Testing

```bash
python -m pytest -v
```

---

## Repository Structure

```text
CVA/
├── app/
│   ├── agents/vision_agent.py       # Multi-model object detection orchestrator (WBF, TTA, tiling, zoom)
│   ├── api/                         # FastAPI routes (detection, camera, concurrency dependencies)
│   ├── config/settings.py           # Pydantic env configuration
│   ├── models/                      # Florence-2, Grounding DINO, RT-DETR engines
│   ├── schemas/detection.py         # Request/response Pydantic schemas
│   └── services/                    # live_tracker, targeting, detection_merger, calibration, visualizer, guardrails, preprocessor, device
├── client/                          # Responsive HTML/CSS/JS UI (image analyzer + live camera)
├── tests/                           # Pytest suite
├── .env.example                     # Configuration template
├── Dockerfile.cpu / Dockerfile.gpu  # Container images
├── docker-compose.yml               # CPU / GPU compose services
├── requirements.txt                 # Core API dependencies
├── requirements-vision.txt          # Torch / Transformers runtime dependencies
├── requirements-dev.txt             # Dev & test dependencies
├── SECURITY.md                      # Deployment & privacy guidance
└── THIRD_PARTY_NOTICES.md           # Upstream model license notices (MIT / Apache-2.0)
```

---

## License & Security

- Repository code is licensed under **Apache-2.0** (see `LICENSE`); active model backbones (Florence-2, Grounding DINO, RT-DETR) use permissive MIT / Apache-2.0 terms (`THIRD_PARTY_NOTICES.md`).
- Before public deployment, add reverse-proxy authentication, terminate TLS, and review `SECURITY.md`.
