"""Download YOLO26n weights and export an ONNX Runtime-compatible graph."""

import os
from pathlib import Path

from ultralytics import YOLO


MODEL_DIR = Path(__file__).resolve().parent / "models"
PT_PATH = MODEL_DIR / "yolo26n.pt"


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    original_directory = Path.cwd()
    try:
        os.chdir(MODEL_DIR)
        model = YOLO("yolo26n.pt")
        exported = Path(model.export(format="onnx", imgsz=640, device="cpu"))
    finally:
        os.chdir(original_directory)
    expected = MODEL_DIR / "yolo26n.onnx"
    if exported.resolve() != expected.resolve():
        exported.replace(expected)
    if not expected.is_file():
        raise RuntimeError(f"ONNX export did not create {expected}")
    print(f"YOLO26n PyTorch weights: {PT_PATH}")
    print(f"YOLO26n ONNX weights: {expected}")


if __name__ == "__main__":
    main()
