# Computer Vision Agent (CVA Studio)

An open-vocabulary computer vision microservice and unified studio UI built with **FastAPI**, **React + Vite + Tailwind**, and permissive **MIT / Apache-2.0** vision models. It detects, localizes, and tracks objects in the background from **live camera streams** (`WS /camera/ws`) or **static images** (`POST /detect`, `POST /detect/annotated`).

- **Interactive Swagger API docs (when running):** `http://127.0.0.1:8000/docs`

---

## Models & Libraries Used

| Capability                    | Chosen Model / Method                                | License    | Role in Pipeline                                                                                                   |
| :---------------------------- | :--------------------------------------------------- | :--------- | :----------------------------------------------------------------------------------------------------------------- |
| **Open Discovery**            | `microsoft/Florence-2-base-ft` (~463 MB)             | MIT        | Runs `<OD>` / `<MORE_DETAILED_CAPTION>` / `<DENSE_REGION_CAPTION>` for unprompted scene discovery.                 |
| **Zero-Shot Localization**    | `IDEA-Research/grounding-dino-tiny` (~689 MB)        | Apache-2.0 | Localizes arbitrary user sentences/lists (`"red coffee mug"`, `"map on a wall"`) with chunked prompts & caching.   |
| **Fast Closed-Set Detection** | `PekingU/rtdetr_r50vd` (~172 MB)                     | Apache-2.0 | High-FPS detector for live open-discovery and matching closed-set targets, falling back to Grounding DINO cleanly. |
| **Live Inter-Frame Tracking** | **OpenCV Lucas-Kanade Optical Flow + Kalman Filter** | Apache-2.0 | Tracks moving boxes smoothly between background transformer AI refreshes with FB error filtering & motion gating.   |
| **Unified Studio UI**         | **React 18 + Vite + Tailwind CSS** (`frontend/`)     | MIT        | Single-workspace UI combining Live Camera and Image Studio, served by FastAPI at `/ui/`.                           |

---

## Architecture Overview

1. **API & Guardrails ([`app/main.py`](app/main.py), [`app/api/`](app/api)):**
   - Exposes `/health`, `/ready`, `/models/status`, `/warmup`, `/detect`, `/detect/annotated`, and `WS /camera/ws`, plus serves the built studio UI at `/ui/`.
   - Enforces upload MIME/byte/pixel limits, per-IP sliding-window rate limiting (`429`), bounded inference concurrency (`503`), and active WebSocket stream caps (`1008`).
2. **Modular Live Tracking ([`app/tracking/`](app/tracking)):**
   - [`kalman.py`](app/tracking/kalman.py): 6-state constant-velocity Kalman box smoother & corner keypoint extraction.
   - [`optical_flow.py`](app/tracking/optical_flow.py): Forward-backward Lucas-Kanade optical-flow tracker, motion ROI extraction, and Hungarian IoU assignment.
   - [`session.py`](app/tracking/session.py): `LiveStreamSession` background AI thread, motion-gated refresh skipping, confirmation hysteresis, and episodic `scene_memory`.
3. **Multi-Model Vision Orchestrator ([`app/agents/vision_agent.py`](app/agents/vision_agent.py)):**
   - Coordinates Florence-2, Grounding DINO, and RT-DETR with thread-safe CUDA OOM CPU recovery, 2×2 overlapping tiling, horizontal-flip TTA, crop-and-zoom verification, confidence calibration, and WBF/NMS deduplication.
4. **Unified Studio UI ([`frontend/`](frontend/)):**
   - Single-workspace React + Vite + Tailwind app switching seamlessly between **Live Camera** and **Image Studio** with prompt chips, interactive object focus, front-camera mirroring, episodic scene memory, and stage-timing telemetry.

---

## Quick Start

Python **3.10–3.12** and Node.js **18+** recommended.

### 1. Backend Setup
```bash
git clone https://github.com/aypx6/ComputerVisionAgent.git
cd ComputerVisionAgent
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# CPU PyTorch (or choose CUDA from https://pytorch.org/get-started/locally/):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-vision.txt
cp .env.example .env
```

### 2. Build the React + Vite + Tailwind UI
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Run the Unified Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in your browser.

*(For frontend hot-reload during UI development, run `cd frontend && npm run dev` alongside Uvicorn and open `http://127.0.0.1:5173/ui/`.)*

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

---

## Repository Structure

```text
ComputerVisionAgent/
├── app/
│   ├── agents/vision_agent.py       # Multi-model orchestrator (WBF, TTA, tiling, zoom, thread-safe OOM recovery)
│   ├── api/                         # FastAPI routes (detection, camera, concurrency dependencies)
│   ├── config/settings.py           # Pydantic env configuration
│   ├── models/                      # Florence-2, Grounding DINO, RT-DETR engines
│   ├── schemas/detection.py         # Request/response Pydantic schemas
│   ├── services/                    # targeting, detection_merger, calibration, visualizer, guardrails, preprocessor, device
│   └── tracking/                    # Modular live tracking package (kalman, optical_flow, session)
├── frontend/                        # React + Vite + Tailwind unified studio UI
├── tests/                           # Pytest suite (59 tests)
├── .env.example                     # Configuration template
├── Dockerfile.cpu / Dockerfile.gpu  # Multi-stage Node + Python containers
└── docker-compose.yml               # CPU / GPU compose services
```

---

## License & Security

- Repository code is licensed under **Apache-2.0** (see `LICENSE`); active model backbones (Florence-2, Grounding DINO, RT-DETR) use permissive MIT / Apache-2.0 terms (`THIRD_PARTY_NOTICES.md`).
- Before public deployment, add reverse-proxy authentication, terminate TLS, and review `SECURITY.md`.
