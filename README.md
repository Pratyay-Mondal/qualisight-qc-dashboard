# QualiSight Edge

**Real-time visual quality control and defect telemetry for industrial manufacturing.** QualiSight Edge is a portfolio MVP for German Industrie 4.0 QA teams: a live inspection console, edge-oriented inference controls, shift analytics, audit export, and an AI-assisted 8D handover.

## Business problem

High-throughput CNC and electronics lines need repeatable visual inspection without adding a round-trip to a remote GPU service for every part. QualiSight Edge demonstrates a local-first inspection workflow: images are analyzed at the edge, defects are associated with part-level telemetry, and a shift supervisor can review containment and root-cause hypotheses. The synthetic dataset makes the complete experience testable without production photos or an external model.

## Architecture

```text
┌────────────────────────────────┐         Browser HTTP / WebSocket         ┌────────────────────────────────┐
│ Next.js App Router + TypeScript│ ◄───────────────────────────────────────► │ FastAPI application            │
│ Dashboard, charts, controls    │                                           │ REST API, stream, report routes│
│ EN/DE preference in localStorage│                                           │ In-memory audit log (max 500)   │
└────────────────────────────────┘                                           └───────────────┬────────────────┘
                                                                                             │
                                             ┌───────────────────────────────────────────────┴─────────┐
                                             │ Inspection pipeline                                      │
                                             │ Known sample: filename + SHA-256 → generated ground truth│
                                             │ Other upload: OpenCV color heuristic + optional YOLO26   │
                                             │ Selected engine: PyTorch or ONNX Runtime CPU             │
                                             └───────────────────────────────────────────────┬─────────┘
                                                                                             │
                                             ┌───────────────────────────────────────────────┴─────────┐
                                             │ 8D report service                                       │
                                             │ Demo fallback (local) | Ollama /api/chat | Cloud chat API│
                                             └─────────────────────────────────────────────────────────┘
```

### Components and responsibilities

- **Browser UI (`frontend/src/app/page.tsx`)** owns operator controls and the current dashboard session: selected language, LLM settings, inspection records, KPI aggregates, chart data, filters, and generated report. Recharts renders trend and defect-distribution charts; the inspection image is shown with an SVG detection overlay. The EN/DE choice and LLM settings are stored in browser `localStorage`; inspection history and telemetry are not restored across page reloads.
- **FastAPI service (`backend/main.py`)** provides health, inspection, benchmark, audit export, report-generation, and WebSocket routes. Image uploads are size-limited and decoded before analysis. The audit log is process-local memory, capped at 500 records; it is not a database and is cleared when the backend restarts.
- **Inference pipeline** first recognizes an unmodified generated fixture using its filename and SHA-256 digest, then uses its generated annotation as reproducible sample ground truth. Other uploads go through a simple OpenCV color/shape heuristic. If local YOLO26 artifacts exist, model inference can supplement custom-upload detections using the selected PyTorch or ONNX Runtime CPU path. The stock `yolo26n` checkpoint is not trained for these defect labels. API results expose the detection source so a ground-truth demo result is not misrepresented as a model prediction.
- **8D report service** receives the current dashboard telemetry and selected report language. Demo mode is produced locally by FastAPI; Ollama requests use its `/api/chat` endpoint; cloud requests use an OpenAI-compatible `/chat/completions` endpoint. The browser sends the configured cloud API key to this backend per report request; the backend then forwards it as a Bearer token to the configured provider.
- **Synthetic fixtures** are generated deterministically by `backend/generate_samples.py`. Their images and `sample_data/ground_truth.json` are versioned with the project so a reviewer can run the demo without customer data, model downloads, or an external LLM.

### Request and event flows

1. On load, the browser polls `GET /api/health` for sample/model availability and Ollama status. The API does not include model weights in the repository; local files under `backend/models/` are optional.
2. **Simulated conveyor:** the browser opens `WS /ws/stream` and sends feed rate, selected engine, and confidence threshold. FastAPI cycles through the generated sample images, runs the inspection path, and sends inspection events (including the image, boxes, class, confidence, latency, and source) to the browser. The browser updates KPIs, charts, viewport, and its audit table from each event.
3. **Manual inspection:** the browser posts an image as multipart form data to `POST /api/inspect` with the selected engine and confidence threshold. The response has the same inspection-result shape and is added to the current dashboard session.
4. **Audit and benchmark:** `GET /api/log` reads the current process's bounded log; `GET /api/export-csv` exports it. `GET /api/export-onnx-benchmark` performs a warm-up and timed runs through the selected local inference path. This is a latency smoke benchmark, not an accuracy evaluation or proof that ONNX is faster on other hardware.
5. **Shift report:** the browser sends telemetry, language, and LLM settings to `POST /api/ai-report`. Demo mode requires no model or network. Ollama and cloud modes call their configured LLM; a provider/network failure is returned to the UI rather than presented as a successful report.

### Runtime and trust boundaries

- **Docker Compose** runs the frontend and API as separate containers. The browser accesses the frontend at port `3000` and API at port `8000` by default; the frontend API URL is a Next.js build-time setting. For local Ollama on Docker Desktop, only the backend container connects to the host through `host.docker.internal:11434`; Ollama is not another Compose service.
- The API enables CORS for the configured local frontend origin(s). The demo does not implement user authentication, authorization, durable storage, or public-ingress protections. Do not expose it directly to the internet or enter production/customer data or credentials in a shared environment.
- Cloud API keys are stored in that browser profile's `localStorage` and sent to the configured backend when generating a report. A person who can access that browser profile or an unprotected backend may be able to access or misuse the key. For a deployed service, move secret custody server-side and add authentication, authorization, secret management, transport security, rate limits, and audit controls.
- LLM-generated root causes and actions are hypotheses for human review, not automated quality decisions. Production deployment requires representative labeled data, measured model quality, station validation, and applicable industrial quality-system controls.

## Features

- Simulated conveyor stream (0.5–5 FPS), confidence threshold, pause/resume, and ONNX/PyTorch mode selection.
- Deterministic CV-generated `scratch`, `dent`, `misalignment`, `solder_bridge`, and pass results, with bounding boxes and confidence overlays.
- Four live quality KPIs, rolling reject-rate chart, defect Pareto chart, inspection audit table, and CSV export.
- Drag/drop and manual image upload.
- Full English/German dashboard language toggle in the header; choice persists in the browser, and 8D reports follow the selected language.
- Demo, local Ollama, or OpenAI-compatible 8D report modes. Cloud key settings are stored in browser `localStorage`, not the source tree.
- Health status reports model files and Ollama connectivity. Demo inspection and report paths work without model weights or an LLM.

## Requirements

- Python 3.11+ (the backend venv uses the active `python3`; Python 3.12 is recommended for broad ML wheel support).
- Node.js 20.9+ and npm.
- Optional: Ollama for local report generation; Docker Compose for containerized setup.

## Quickstart

From the repository root:

```bash
# Create synthetic image fixtures and ground truth
python3 -m venv backend/.venv
source backend/.venv/bin/activate
python -m pip install -r backend/requirements.txt
python backend/generate_samples.py

# Terminal 1: API
cd backend
../backend/.venv/bin/uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Dashboard
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The API health check is at [http://localhost:8000/api/health](http://localhost:8000/api/health). The backend test suite runs with `cd backend && .venv/bin/pytest -q`.

## Docker Compose

For the local Ollama already installed on the host, verify the service and model first. If Ollama is not running, start it; if Gemma 4 is not listed, pull it:

```bash
ollama serve
ollama pull gemma4
ollama list
```

In another terminal, from the project root:

```bash
docker compose up --build
```

Open [http://localhost:3000](http://localhost:3000); the API is at [http://localhost:8000](http://localhost:8000). The Compose backend points to the host Ollama at `http://host.docker.internal:11434`; it does not download or run a second LLM container. The dashboard defaults to **Local Ollama** with model `gemma4:latest`; the API health check discovers the configured Ollama URL and installed model names.

The checked-in synthetic images are ready to use; regenerate them with `python3 backend/generate_samples.py` if needed. YOLO model files are optional and ignored by Git; if present under `backend/models/`, the Compose bind mount makes them available to the backend. The backend image installs CPU-only PyTorch because inference runs on CPU, avoiding the unnecessary CUDA runtime packages. A cloud LLM key is entered in dashboard settings and is not placed in Compose configuration. To stop the system, press `Ctrl+C` in the Compose terminal or run `docker compose down` from the project root. To rebuild after code changes, run `docker compose up --build`.

Docker defaults to host ports `3000` (frontend) and `8000` (API). If either port is occupied, the compose file accepts host-port overrides and passes the browser-reachable API URL into the frontend build:

```bash
FRONTEND_PORT=3001 API_PORT=8001 NEXT_PUBLIC_API_URL=http://localhost:8001 docker compose up --build
```

Open the frontend at `http://localhost:3001`. `NEXT_PUBLIC_API_URL` is a Next.js build-time setting, so rebuild the frontend image after changing it.

## YOLO26 and ONNX edge benchmark

The backend detects YOLO26n `.pt` and `.onnx` artifacts under `backend/models/`. Known generated sample images use their checked-in ground-truth annotations to keep the demo repeatable; custom uploads use the color-segmentation CV analyzer and optionally combine predictions from a YOLO26 model file. The stock YOLO26n checkpoint is not trained for these industrial defect classes. The UI and API identify whether a result came from sample ground truth, the CV analyzer, or a model-plus-CV path. `/api/export-onnx-benchmark` runs one warm-up and five timed passes through the custom CV pipeline, including model inference when its selected artifact is present; it is not an accuracy benchmark and should not be presented as a validated model-performance comparison. For a real trained industrial detector, export weights in a Python environment with compatible PyTorch, Ultralytics, and ONNX Runtime packages:

```bash
cd backend
mkdir -p models
# Downloads yolo26n.pt and exports models/yolo26n.onnx.
.venv/bin/python setup_models.py
```

ONNX Runtime CPU can reduce framework startup overhead and improve CPU inference throughput through graph/operator optimization. Deploying the ONNX graph also avoids shipping the full PyTorch runtime, reducing the environment and baseline RAM footprint; weight-file size is not guaranteed to shrink, while optional quantization can reduce model size and runtime memory further. Actual latency, memory, and accuracy depend on the trained model, operator support, quantization, and edge CPU. This MVP deliberately does not claim measured YOLO26 performance: it uses the local deterministic CV analyzer as a reproducible fallback until compatible weights are supplied. Train/fine-tune on labeled factory imagery before treating predictions as production quality decisions.

## AI shift-supervisor assistant

In the dashboard select **LLM Settings**:

- **Demo fallback** produces a structured 8D handover immediately without network or model dependencies.
- **Local Ollama** defaults to model `gemma4:latest`. On the host, start `ollama serve` and run `ollama pull gemma4`; Compose configures the backend to connect through `http://host.docker.internal:11434`.
- **OpenAI-compatible cloud API** accepts a provider base URL, model, and API key. The key is kept in this browser's localStorage and sent with a report request to the configured backend; protect the local backend and browser profile accordingly.

All generated root causes are explicitly hypotheses; supervisors should verify them against process evidence before acting.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | Service, model-file, sample-data, and Ollama status |
| POST | `/api/inspect` | Multipart image inspection |
| WS | `/ws/stream` | Live sample conveyor |
| GET | `/api/export-onnx-benchmark` | ONNX artifact state and local CV latency benchmark |
| GET | `/api/log` | Current process inspection records |
| GET | `/api/export-csv` | Download inspection audit CSV |
| POST | `/api/ai-report` | Demo/Ollama/cloud 8D report |

## MLOps roadmap

1. Establish golden datasets by part family and station, with calibrated labels and traceable lot/tool metadata.
2. Monitor per-class precision/recall, confidence distributions, false-reject rates, and defect rates by lot and shift; alert on control-limit breaches.
3. Track image brightness, color histograms, focus/sharpness, and camera exposure so lighting or optics drift is distinguished from process drift.
4. Route low-confidence and operator-overturned results to a reviewed annotation queue; use active learning to prioritize diverse examples.
5. Version datasets, labels, model artifacts, preprocessing, thresholds, and station configuration together. Validate on a holdout set and staged line before model promotion.
6. Canary-rollout the model and monitor latency/memory on target edge hardware; retain rollback artifacts and an auditable human sign-off path.

## Current MVP scope

This is a demo/reference implementation, not a validated safety or regulatory quality system. Known synthetic samples are scored from generated ground truth, and custom uploads use a simple color-segmentation heuristic, optionally combined with a stock YOLO26n checkpoint that is not trained for industrial defect classes. Production use requires representative data, an appropriately trained and independently evaluated model, secure deployment, operator validation, and appropriate quality-system controls.


## Dashboard Preview

<img width="1711" height="990" alt="Bildschirmfoto 2026-11-29 um 10 39 18 AM" src="https://github.com/user-attachments/assets/d36854e5-36cc-4617-b90a-0661cdfd2cc5" />

*Live inspection dashboard with KPIs, defect analytics, and audit log.*

<img width="1704" height="985" alt="Bildschirmfoto 2026-11-29 um 10 40 12 AM" src="https://github.com/user-attachments/assets/c7a31237-80cc-40b6-8fd0-54d1cf6aa484" />

*German interface with the shift root-cause report.*
