from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import ReportRequest, _parse_report, app

client = TestClient(app)
SAMPLE = Path(__file__).resolve().parents[2] / "sample_data" / "images"


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["sample_count"] == 15


def test_local_llm_defaults_to_gemma4():
    settings = ReportRequest(mode="ollama")
    assert settings.model == "gemma4:latest"
    assert settings.base_url == "http://localhost:11434"


def test_gemma_fenced_json_report_is_parsed():
    report = _parse_report('```json\n{"d4_root_cause":"Check fixture wear","priority":"High"}\n```')
    assert report == {"d4_root_cause": "Check fixture wear", "priority": "High"}


@pytest.mark.parametrize(
    ("filename", "expected_class"),
    [
        ("part_01_cnc_plate_scratch.png", "scratch"),
        ("part_02_pcb_dent.png", "dent"),
        ("part_03_cnc_plate_misalignment.png", "misalignment"),
        ("part_04_pcb_solder_bridge.png", "solder_bridge"),
        ("part_05_pcb_pass.png", "pass"),
    ],
)
def test_inspect_generated_sample(filename, expected_class):
    image = SAMPLE / filename
    with image.open("rb") as file:
        response = client.post(
            "/api/inspect?engine=onnx&confidence_threshold=0.35",
            files={"file": (image.name, file, "image/png")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["passed"] is (expected_class == "pass")
    assert body["inference_backend"].startswith("synthetic_ground_truth")
    if expected_class != "pass":
        assert body["detections"][0]["class"] == expected_class
        assert len(body["detections"][0]["bbox"]) == 4


def test_inspect_pytorch_mode():
    image = SAMPLE / "part_01_cnc_plate_scratch.png"
    with image.open("rb") as file:
        response = client.post(
            "/api/inspect?engine=pytorch",
            files={"file": (image.name, file, "image/png")},
        )
    assert response.status_code == 200
    assert response.json()["engine"] == "pytorch"
    assert response.json()["detections"][0]["class"] == "scratch"
    assert response.json()["latency_ms"] > 0


@pytest.mark.parametrize(
    ("filename", "expected_class"),
    [
        ("part_01_cnc_plate_scratch.png", "scratch"),
        ("part_02_pcb_dent.png", "dent"),
        ("part_03_cnc_plate_misalignment.png", "misalignment"),
        ("part_04_pcb_solder_bridge.png", "solder_bridge"),
        ("part_05_pcb_pass.png", "pass"),
    ],
)
def test_custom_upload_uses_cv_analyzer(filename, expected_class):
    image = SAMPLE / filename
    with image.open("rb") as file:
        response = client.post(
            "/api/inspect?engine=onnx",
            files={"file": ("operator-upload.png", file, "image/png")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["inference_backend"] in ("yolo26_onnx+synthetic_cv", "synthetic_cv_fallback")
    assert body["passed"] is (expected_class == "pass")
    if expected_class != "pass":
        assert body["detections"][0]["class"] == expected_class


def test_export_onnx_benchmark():
    response = client.get("/api/export-onnx-benchmark")
    assert response.status_code == 200
    assert response.json()["benchmarks"]["onnx"]["runs"] == 5


def test_demo_report():
    response = client.post(
        "/api/ai-report",
        json={"mode": "demo", "telemetry": {"total_inspected": 12, "defect_counts": {"scratch": 3}}},
    )
    assert response.status_code == 200
    assert "d4_root_cause" in response.json()["report"]


def test_demo_report_uses_german_when_requested():
    response = client.post(
        "/api/ai-report",
        json={
            "mode": "demo",
            "language": "de",
            "telemetry": {"total_inspected": 12, "defect_counts": {"scratch": 3}},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "Demo-Schichtbericht"
    assert "Kratzer" in body["report"]["d2_problem"]
    assert body["report"]["priority"] == "Eindämmung erforderlich"


def test_cloud_report_forwards_key_and_selected_language(monkeypatch):
    observed = {}

    class MockResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"d1_team":"Team"}'}}]}

    class MockAsyncClient:
        def __init__(self, timeout):
            observed["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def post(self, url, json, headers):
            observed.update(url=url, payload=json, headers=headers)
            return MockResponse()

    monkeypatch.setattr("main.httpx.AsyncClient", MockAsyncClient)
    response = client.post(
        "/api/ai-report",
        json={
            "mode": "cloud",
            "language": "de",
            "model": "test-model",
            "base_url": "https://llm.example/v1",
            "api_key": "test-secret",
        },
    )

    assert response.status_code == 200
    assert observed["url"] == "https://llm.example/v1/chat/completions"
    assert observed["headers"]["Authorization"] == "Bearer test-secret"
    assert "in German" in observed["payload"]["messages"][0]["content"]


def test_cloud_report_requires_api_key():
    response = client.post(
        "/api/ai-report",
        json={"mode": "cloud", "base_url": "https://llm.example/v1"},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "An API key is required for cloud mode."


def test_websocket_stream():
    with client.websocket_connect("/ws/stream") as websocket:
        websocket.send_json({"fps": 5, "engine": "onnx", "confidence_threshold": 0.35})
        message = websocket.receive_json()
        assert message["type"] == "inspection"
        assert "detections" in message["data"]
