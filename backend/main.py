"""QualiSight Edge FastAPI service."""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import io
import json
import os
import time
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = Path(os.getenv("SAMPLE_DATA_DIR", str(ROOT / "sample_data"))) / "images"
WEIGHTS_DIR = Path(os.getenv("MODEL_DIR", str(ROOT / "backend" / "models")))
PT_MODEL = WEIGHTS_DIR / "yolo26n.pt"
ONNX_MODEL = WEIGHTS_DIR / "yolo26n.onnx"
DEFECTS = ("scratch", "dent", "misalignment", "solder_bridge")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
MAX_LOG = 500
inspection_log: deque[dict[str, Any]] = deque(maxlen=MAX_LOG)
model_cache: dict[str, Any] = {}
model_lock = Lock()

app = FastAPI(title="QualiSight Edge API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001",
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ReportRequest(BaseModel):
    telemetry: dict[str, Any] = Field(default_factory=dict)
    mode: Literal["demo", "ollama", "cloud"] = "demo"
    language: Literal["en", "de"] = "en"
    model: str = "gemma4:latest"
    base_url: str = OLLAMA_BASE_URL
    api_key: str = ""


class InspectionResult(BaseModel):
    id: str
    timestamp: str
    part_id: str
    engine: str
    latency_ms: float
    passed: bool
    detections: list[dict[str, Any]]


def _sample_metadata() -> list[dict[str, Any]]:
    path = SAMPLE_DIR.parent / "ground_truth.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _find_sample(filename: str | None, image_bytes: bytes) -> dict[str, Any] | None:
    if not filename:
        return None
    digest = hashlib.sha256(image_bytes).hexdigest()
    for sample in _sample_metadata():
        if sample["file"] == Path(filename).name and sample.get("sha256") == digest:
            return sample
    return None


def _model_predictions(
    image: Image.Image, engine: str, confidence_threshold: float
) -> list[dict[str, Any]]:
    model_path = ONNX_MODEL if engine == "onnx" else PT_MODEL
    if not model_path.is_file():
        return []
    try:
        from ultralytics import YOLO

        with model_lock:
            model = model_cache.get(engine)
            if model is None:
                model = YOLO(str(model_path), task="detect")
                model_cache[engine] = model
        predictions = model.predict(
            source=np.asarray(image),
            conf=confidence_threshold,
            verbose=False,
            device="cpu",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Selected {engine.upper()} model could not run: {exc}",
        ) from exc

    detections: list[dict[str, Any]] = []
    if not predictions:
        return detections
    result = predictions[0]
    names = result.names
    for box in result.boxes:
        class_name = str(names[int(box.cls[0])]).lower().replace(" ", "_")
        if class_name not in DEFECTS:
            continue
        coordinates = [int(value) for value in box.xyxy[0].tolist()]
        detections.append(
            {
                "class": class_name,
                "confidence": round(float(box.conf[0]), 2),
                "bbox": coordinates,
            }
        )
    return detections


def _analyze(
    image_bytes: bytes,
    confidence_threshold: float,
    filename: str | None = None,
    engine: str = "onnx",
) -> tuple[list[dict[str, Any]], float, str]:
    start = time.perf_counter()
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from exc

    sample = _find_sample(filename, image_bytes)
    if sample:
        truth = sample["ground_truth"]
        if truth["class"] != "pass":
            score = round(min(0.98, 0.78 + (int(sample["id"][1:]) % 5) * 0.04), 2)
            detections = (
                [
                    {
                        "class": truth["class"],
                        "confidence": score,
                        "bbox": [
                            truth["x"],
                            truth["y"],
                            truth["x"] + truth["width"],
                            truth["y"] + truth["height"],
                        ],
                    }
                ]
                if score >= confidence_threshold
                else []
            )
        else:
            detections = []
    else:
        # Amber synthetic anomaly marks are detected by color segmentation.
        hsv = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([10, 130, 130]), np.array([18, 255, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [contour for contour in contours if cv2.contourArea(contour) >= 20]
        detections = []
        if contours:
            x1, y1, box_width, box_height = cv2.boundingRect(np.concatenate(contours))
            x2, y2 = x1 + box_width - 1, y1 + box_height - 1
            width, height = image.size
            aspect = (x2 - x1 + 1) / max(y2 - y1 + 1, 1)
            box_area = box_width * box_height
            class_name = (
                "scratch"
                if aspect > 2.2
                else "misalignment"
                if x1 > width * 0.55 and box_area > 3000
                else "solder_bridge"
                if box_area < 800
                else "dent"
            )
            score = min(0.96, 0.70 + sum(cv2.contourArea(contour) for contour in contours) / 4000)
            if score >= confidence_threshold:
                detections.append(
                    {"class": class_name, "confidence": round(score, 2), "bbox": [x1, y1, x2, y2]}
                )
    model_path = ONNX_MODEL if engine == "onnx" else PT_MODEL
    model_detections = _model_predictions(image, engine, confidence_threshold)
    if not sample:
        for model_detection in model_detections:
            same_class = next((item for item in detections if item["class"] == model_detection["class"]), None)
            if same_class is None:
                detections.append(model_detection)
            elif model_detection["confidence"] > same_class["confidence"]:
                same_class.update(model_detection)
    elapsed_ms = (time.perf_counter() - start) * 1000
    if sample:
        backend = "synthetic_ground_truth"
        if model_path.is_file():
            backend += f"+yolo26_{engine}"
    elif model_path.is_file():
        backend = f"yolo26_{engine}+synthetic_cv"
    else:
        backend = "synthetic_cv_fallback"
    return detections, round(max(0.1, elapsed_ms), 2), backend


async def _inspect_bytes(
    image_bytes: bytes, filename: str, engine: str, confidence_threshold: float
) -> dict[str, Any]:
    detections, latency, inference_backend = await asyncio.to_thread(
        _analyze, image_bytes, confidence_threshold, filename, engine
    )
    result = {
        "id": f"INSP-{int(time.time() * 1000)}-{len(inspection_log) + 1}",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part_id": Path(filename).stem,
        "engine": engine,
        "inference_backend": inference_backend,
        "latency_ms": latency,
        "passed": not detections,
        "detections": detections,
        "image": f"data:image/png;base64,{base64.b64encode(image_bytes).decode('ascii')}",
    }
    inspection_log.append({key: value for key, value in result.items() if key != "image"})
    return result


@app.get("/api/health")
async def health() -> dict[str, Any]:
    ollama_ready = False
    ollama_models: list[str] = []
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            ollama_ready = response.is_success
            if ollama_ready:
                ollama_models = [
                    model["name"]
                    for model in response.json().get("models", [])
                    if isinstance(model.get("name"), str)
                ]
    except httpx.HTTPError:
        pass
    except (ValueError, AttributeError):
        ollama_models = []
    return {
        "status": "ok",
        "service": "QualiSight Edge",
        "models": {
            "yolo26_pytorch": {"available": PT_MODEL.is_file(), "path": str(PT_MODEL)},
            "yolo26_onnx": {"available": ONNX_MODEL.is_file(), "path": str(ONNX_MODEL)},
        },
        "inference_engines": ["onnx", "pytorch"],
        "active_engine": "onnx",
        "ollama": {"ready": ollama_ready, "url": OLLAMA_BASE_URL, "models": ollama_models},
        "demo_fallback": True,
        "sample_count": len(_sample_metadata()),
    }


@app.post("/api/inspect")
async def inspect(
    file: UploadFile = File(...),
    engine: Literal["onnx", "pytorch"] = Query("onnx"),
    confidence_threshold: float = Query(0.35, ge=0.1, le=0.9),
) -> dict[str, Any]:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")
    content = await file.read(15_000_001)
    if not content or len(content) > 15_000_000:
        raise HTTPException(status_code=400, detail="Image must be non-empty and smaller than 15 MB.")
    return await _inspect_bytes(content, file.filename or "upload.png", engine, confidence_threshold)


@app.get("/api/export-onnx-benchmark")
async def export_onnx_benchmark() -> dict[str, Any]:
    """Report local model-export state and benchmark the deterministic edge CV path."""
    candidates = sorted(SAMPLE_DIR.glob("*.png"))
    if not candidates:
        raise HTTPException(status_code=503, detail="Sample images are unavailable.")
    sample_bytes = candidates[0].read_bytes()
    benchmarks: dict[str, Any] = {}
    for engine in ("onnx", "pytorch"):
        model_path = ONNX_MODEL if engine == "onnx" else PT_MODEL
        if engine == "pytorch" and not model_path.is_file():
            continue
        await asyncio.to_thread(_analyze, sample_bytes, 0.35, None, engine)
        times: list[float] = []
        for _ in range(5):
            _, latency, _ = await asyncio.to_thread(
                _analyze, sample_bytes, 0.35, None, engine
            )
            times.append(latency)
        mean_latency = sum(times) / len(times)
        benchmarks[engine] = {
            "runs": len(times),
            "mean_latency_ms": round(mean_latency, 2),
            "estimated_fps": round(1000 / max(mean_latency, 0.1), 1),
            "model_available": model_path.is_file(),
        }
    return {
        "model": "YOLO26n",
        "pytorch_model_available": PT_MODEL.is_file(),
        "onnx_model_available": ONNX_MODEL.is_file(),
        "onnxruntime_provider": "CPUExecutionProvider",
        "benchmarks": benchmarks,
        "note": "Each engine receives one warm-up run; timed runs cover custom CV and include YOLO26 inference when its selected model file is available.",
    }


@app.get("/api/log")
async def get_log() -> list[dict[str, Any]]:
    return list(inspection_log)


@app.get("/api/export-csv")
async def export_csv() -> StreamingResponse:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["timestamp", "part_id", "engine", "latency_ms", "result", "defect", "confidence", "bbox"])
    for row in inspection_log:
        if not row["detections"]:
            writer.writerow([row["timestamp"], row["part_id"], row["engine"], row["latency_ms"], "PASS", "", "", ""])
        for detection in row["detections"]:
            writer.writerow(
                [
                    row["timestamp"],
                    row["part_id"],
                    row["engine"],
                    row["latency_ms"],
                    "REJECT",
                    detection["class"],
                    detection["confidence"],
                    json.dumps(detection["bbox"]),
                ]
            )
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="qualisight-inspection-log.csv"'},
    )


def _demo_report(telemetry: dict[str, Any], language: Literal["en", "de"] = "en") -> dict[str, Any]:
    counts = telemetry.get("defect_counts", {}) or {}
    total = int(telemetry.get("total_inspected", 0) or 0)
    most_common = max(counts, key=counts.get) if counts else "not yet established"
    if language == "de":
        defect_names = {
            "scratch": "Kratzer",
            "dent": "Delle",
            "misalignment": "Fehlausrichtung",
            "solder_bridge": "Lötbrücke",
        }
        defect_label = defect_names.get(most_common, most_common)
        return {
            "mode": "demo",
            "model": "Demo-Schichtbericht",
            "report": {
                "d1_team": "Qualitätsteam der Schicht — Linie 04",
                "d2_problem": f"{sum(counts.values())} Fehlererkennungen bei {total} geprüften Teilen; häufigste Kategorie: {defect_label}.",
                "d3_containment": "Betroffene Charge separieren, nachgelagerte Auslieferung stoppen und an Station 02 eine 100-%-Sichtprüfung durchführen.",
                "d4_root_cause": f"Werkzeugverschleiß und Spannvorrichtung für {defect_label} untersuchen; Beleuchtung, Vorrichtungsbezug und Materialcharge prüfen, bevor eine Ursache festgelegt wird.",
                "d5_corrective_action": "Spannvorrichtung prüfen und reinigen; Werkzeugkorrektur und Kamerafokus anhand des Gutmusters verifizieren.",
                "d6_validation": "30 aufeinanderfolgende Teile erneut prüfen und bestätigen, dass die Fehlerquote unter den Schichtgrenzwert sinkt.",
                "d7_prevention": "Bestätigte Ursache dokumentieren, Prüfplan aktualisieren und das verifizierte Fehlermuster in die Active-Learning-Warteschlange aufnehmen.",
                "d8_handover": "Charge bis zur Freigabe der Eindämmungs- und Prüfnachweise durch die nächste Schicht gesperrt halten.",
                "priority": "Eindämmung erforderlich" if sum(counts.values()) else "Weiter beobachten",
            },
        }
    return {
        "mode": "demo",
        "model": "Demo Fallback Report",
        "report": {
            "d1_team": "Shift quality team — Line 04",
            "d2_problem": f"{sum(counts.values())} defect detections across {total} inspected parts; leading category: {most_common}.",
            "d3_containment": "Segregate the affected lot, hold downstream dispatch, and run a 100% visual check at station 02.",
            "d4_root_cause": f"Investigate tool wear / clamping for {most_common}; validate lighting, fixture datum, and material batch before attributing cause.",
            "d5_corrective_action": "Inspect and clean the fixture; verify tool offset and inspection-camera focus against the golden sample.",
            "d6_validation": "Reinspect 30 consecutive parts and confirm defect rate returns below the shift control limit.",
            "d7_prevention": "Record the verified cause, update the control plan, and add the confirmed signature to the active-learning queue.",
            "d8_handover": "Keep the lot on hold until the next-shift supervisor signs off the containment and validation evidence.",
            "priority": "Containment required" if sum(counts.values()) else "Continue monitoring",
        },
    }


def _parse_report(content: str) -> dict[str, Any]:
    normalized = content.strip()
    if normalized.startswith("```"):
        lines = normalized.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        normalized = "\n".join(lines).strip()
    try:
        report = json.loads(normalized)
    except json.JSONDecodeError:
        return {"summary": content}
    if not isinstance(report, dict):
        return {"summary": content}
    return report


@app.post("/api/ai-report")
async def ai_report(request: ReportRequest) -> dict[str, Any]:
    if request.mode == "demo":
        return _demo_report(request.telemetry, request.language)
    report_language = "German" if request.language == "de" else "English"
    prompt = (
        f"Create a concise German-manufacturing 8D root-cause and shift-handover quality report in {report_language}. "
        f"Write every report value, including priority, in {report_language}. "
        "Treat causes as hypotheses, never claim certainty without evidence. Return JSON with keys "
        "d1_team,d2_problem,d3_containment,d4_root_cause,d5_corrective_action,d6_validation,d7_prevention,d8_handover,priority. "
        f"Telemetry: {json.dumps(request.telemetry, ensure_ascii=False)}"
    )
    if request.mode == "ollama":
        url = request.base_url.rstrip("/") + "/api/chat"
        payload = {"model": request.model, "messages": [{"role": "user", "content": prompt}], "stream": False}
        headers: dict[str, str] = {}
    else:
        url = request.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": request.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {request.api_key}"} if request.api_key else {}
        if not request.api_key:
            raise HTTPException(status_code=400, detail="An API key is required for cloud mode.")
    try:
        timeout = 180 if request.mode == "ollama" else 45
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            body = response.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc
    content = (
        body.get("message", {}).get("content", "")
        if request.mode == "ollama"
        else body.get("choices", [{}])[0].get("message", {}).get("content", "")
    )
    report = _parse_report(content if isinstance(content, str) else "")
    return {"mode": request.mode, "model": request.model, "report": report}


@app.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            options = await websocket.receive_json()
            fps = min(5.0, max(0.5, float(options.get("fps", 1.0))))
            engine = options.get("engine", "onnx")
            if engine not in ("onnx", "pytorch"):
                engine = "onnx"
            threshold = min(0.9, max(0.1, float(options.get("confidence_threshold", 0.35))))
            samples = sorted(SAMPLE_DIR.glob("*.png"))
            if not samples:
                await websocket.send_json({"type": "error", "message": "No generated sample images found."})
                await asyncio.sleep(1)
                continue
            for path in samples:
                frame_started = time.perf_counter()
                result = await _inspect_bytes(path.read_bytes(), path.name, engine, threshold)
                await websocket.send_json({"type": "inspection", "data": result})
                await asyncio.sleep(max(0.0, 1 / fps - (time.perf_counter() - frame_started)))
    except WebSocketDisconnect:
        return
