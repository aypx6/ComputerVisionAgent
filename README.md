# Computer Vision Agent (CVA Studio)

[![CI](https://github.com/aypx6/computer_vision_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/aypx6/computer_vision_agent/actions/workflows/ci.yml)

An open-vocabulary computer vision microservice and unified studio UI built with **FastAPI**, **React + Vite + Tailwind**, and permissive **MIT / Apache-2.0** vision models. It detects, localizes, and tracks objects in **live camera streams** (`WS /camera/ws`) and **static images** (`POST /detect`, `POST /detect/annotated`).

- **Studio UI (when running):** `http://127.0.0.1:8000/` (redirects to `/ui/`)
- **Interactive Swagger API docs:** `http://127.0.0.1:8000/docs`

---

## Models & Libraries Used

| Capability | Chosen Model / Method | License | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| **Open Discovery** | `microsoft/Florence-2-base-ft` (~463 MB) | MIT | Runs `<OD>` / `<MORE_DETAILED_CAPTION>` / `<DENSE_REGION_CAPTION>` for unprompted scene discovery. |
| **Zero-Shot Localization** | `IDEA-Research/grounding-dino-tiny` (~689 MB) | Apache-2.0 | Localizes arbitrary user sentences or target lists (`"red coffee mug"`, `"map on a wall"`) with chunked prompts and visual-backbone caching. |
| **Fast Closed-Set Detection** | `PekingU/rtdetr_r50vd` (~172 MB) | Apache-2.0 | Fast detector used for CPU `balanced` / live open discovery and COCO-vocab targeted queries, falling back cleanly to Grounding DINO. |
| **Live Inter-Frame Tracking** | **OpenCV Lucas-Kanade Optical Flow + Kalman Filter** | Apache-2.0 | Smoothly tracks moving boxes between background transformer refreshes with forward-backward filtering, motion gating, and confirmation hysteresis. |
| **Unified Studio UI** | **React 18 + Vite + Tailwind CSS** (`frontend/`) | MIT | Single-workspace UI with **Live Camera** and **Image Studio**, interactive box hover/focus, per-class color HUD, front-camera mirroring, and stage timings. |

Weights are downloaded lazily **per engine on first use** (e.g., `balanced` on CPU loads only RT-DETR; targeted custom prompts load only Grounding DINO) and cached locally by Hugging Face. Call `POST /warmup` or set `PRELOAD_MODELS_ON_STARTUP=true` to preload all enabled engines upfront.

---

## Detection Profiles

| Profile | Typical Latency | Best Used For |
| :--- | :--- | :--- |
| **Balanced** | Fast (default in Live Camera) | Smooth camera streaming and quick static checks (`0.35` box threshold; uses RT-DETR on CPU for open discovery). |
| **Comprehensive** | Moderate (default in Image Studio) | Everyday static photo analysis (`0.30` threshold; combines Florence-2 discovery + Grounding DINO localization + zoom verify). |
| **High Recall** | Slower, highest accuracy | Small, occluded, or distant objects (`0.18` box threshold + 2×2 overlapping tiling + optional horizontal-flip TTA). |

---

## Architecture Overview

1. **API & Guardrails ([`app/main.py`](app/main.py), [`app/api/`](app/api)):**
   - Serves `/health`, `/ready`, `/models/status`, `/warmup`, `/detect`, `/detect/annotated`, and `WS /camera/ws`, plus mounts `frontend/dist` at `/ui/`.
   - [`app/services/guardrails.py`](app/services/guardrails.py) enforces per-IP sliding-window rate limits (`429`), bounded inference concurrency (`503`), and active WebSocket stream caps (`1008`).
2. **Modular Live Tracking ([`app/tracking/`](app/tracking)):**
   - [`kalman.py`](app/tracking/kalman.py): 6-state constant-velocity Kalman box smoother and corner keypoint extractor.
   - [`optical_flow.py`](app/tracking/optical_flow.py): Forward-backward Lucas-Kanade tracker, motion ROI extraction, and Hungarian IoU association.
   - [`session.py`](app/tracking/session.py): Background AI worker thread, motion-gated skips, confirmation hysteresis, and episodic `scene_memory`.
3. **Multi-Model Orchestrator ([`app/agents/vision_agent.py`](app/agents/vision_agent.py)):**
   - Coordinates Florence-2, Grounding DINO, and RT-DETR with per-engine lazy loading, thread-safe CUDA OOM CPU recovery, 2×2 overlapping tiling, TTA, crop zoom verification, temperature calibration, and WBF/NMS deduplication.
4. **Visualization ([`frontend/src/lib/overlay.js`](frontend/src/lib/overlay.js), [`app/services/visualizer.py`](app/services/visualizer.py)):**
   - Per-class color palette, L-shaped corner brackets, spotlight dimming on focused/targeted objects, collision-free label pills with confidence bars, and matching annotated JPEG export.

---

## Quick Start (Local)

Python **3.10–3.12** and Node.js **18+** recommended.

### 1. Backend Setup
```bash
git clone https://github.com/aypx6/computer_vision_agent.git
cd computer_vision_agent
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# CPU PyTorch (or install CUDA wheels from https://pytorch.org/get-started/locally/):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-vision.txt
cp .env.example .env
```

### 2. Build the React + Vite + Tailwind UI
```bash
cd frontend
npm ci
npm run build
cd ..
```

### 3. Run the Unified Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in your browser. Uploading or dropping a photo in **Image Studio** analyzes it automatically; click **Analyze Image** to re-run after changing prompt, profile, or tiling.

*(For frontend hot-reload during UI development, run `cd frontend && npm run dev` alongside Uvicorn and open `http://127.0.0.1:5173/ui/`.)*

---

## Docker

### CPU Container
```bash
cp .env.example .env   # optional; container also starts with defaults
docker compose up --build
```

### NVIDIA CUDA GPU Container
Requires the NVIDIA Container Toolkit on the host:
```bash
docker compose --profile gpu up --build
```

Model weights are persisted across container restarts in the named `hf_cache` volume (`/root/.cache/huggingface`).

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -v
python -m compileall -q app tests
```

---

## Repository Structure

```text
computer_vision_agent/
├── app/
│   ├── agents/vision_agent.py       # Multi-model orchestrator (lazy loading, tiling, TTA, zoom, OOM recovery)
│   ├── api/                         # FastAPI endpoints (detection, camera WebSocket)
│   ├── config/settings.py           # Pydantic env configuration
│   ├── models/                      # Florence-2, Grounding DINO, RT-DETR engines
│   ├── schemas/detection.py         # Request/response Pydantic schemas
│   ├── services/                    # targeting, detection_merger, confidence_calibration, visualizer, guardrails, image_preprocessor, device
│   └── tracking/                    # Modular live tracking (kalman, optical_flow, session)
├── frontend/                        # React + Vite + Tailwind unified studio UI
├── tests/                           # Pytest suite (60 tests)
├── .env.example                     # Configuration template
├── Dockerfile.cpu / Dockerfile.gpu  # Multi-stage Node + Python containers
├── docker-compose.yml               # CPU / GPU Compose services
├── requirements.txt                 # Core API, OpenCV, tracking, Pydantic deps
├── requirements-vision.txt          # PyTorch, Transformers, timm, einops, safetensors
└── requirements-dev.txt             # Test tooling (pytest, httpx)
```

---

## License & Security

- Repository code is licensed under **Apache-2.0** (see `LICENSE`); active model backbones (Florence-2, Grounding DINO, RT-DETR) use permissive MIT / Apache-2.0 terms (`THIRD_PARTY_NOTICES.md`).
- Before public deployment, add reverse-proxy authentication, terminate TLS, and review `SECURITY.md`.
