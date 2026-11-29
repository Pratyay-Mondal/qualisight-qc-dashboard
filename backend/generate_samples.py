"""Generate deterministic synthetic industrial inspection samples."""

from __future__ import annotations

import json
import hashlib
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "sample_data" / "images"
LABELS = ("scratch", "dent", "misalignment", "solder_bridge", "pass")


def _plate(draw: ImageDraw.ImageDraw, rng: random.Random) -> None:
    draw.rounded_rectangle((76, 62, 564, 418), radius=18, fill="#7e8d98", outline="#d6e0e5", width=5)
    for y in range(94, 400, 18):
        shade = 132 + (y % 4) * 5 + rng.randint(-2, 2)
        draw.line((88, y, 552, y), fill=(shade, shade + 7, shade + 12), width=1)
    for x, y in ((120, 110), (520, 110), (120, 370), (520, 370)):
        draw.ellipse((x - 15, y - 15, x + 15, y + 15), fill="#202c35", outline="#c8d3d8", width=4)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#465661")
    draw.rectangle((214, 152, 426, 326), outline="#afbdc4", width=5)
    draw.rectangle((228, 166, 412, 312), fill="#61737d", outline="#aebbc2", width=2)


def _pcb(draw: ImageDraw.ImageDraw) -> None:
    draw.rounded_rectangle((62, 54, 578, 426), radius=14, fill="#12664f", outline="#72b59b", width=5)
    for x in range(84, 567, 24):
        draw.ellipse((x, 65, x + 7, 72), fill="#d0b979")
        draw.ellipse((x, 408, x + 7, 415), fill="#d0b979")
    draw.rectangle((180, 138, 454, 338), fill="#154e45", outline="#9dbd8f", width=3)
    for x in range(208, 438, 34):
        draw.rectangle((x, 166, x + 18, 194), fill="#d0d4c2", outline="#586c65")
        draw.rectangle((x, 278, x + 18, 306), fill="#d0d4c2", outline="#586c65")
        draw.line((x + 9, 194, x + 9, 258), fill="#d0af6b", width=3)
        draw.line((x + 9, 258, x + 9, 278), fill="#d0af6b", width=3)
    draw.rectangle((92, 178, 152, 292), fill="#1c2a2b", outline="#bac8a9", width=3)
    draw.text((96, 188), "U1", fill="#c6d6bc")


def _defect(draw: ImageDraw.ImageDraw, label: str) -> dict[str, int | str]:
    # Defect marks use the same amber family so the CV detector can find them.
    if label == "scratch":
        box = (286, 208, 382, 228)
        draw.line((box[0], box[1], box[2], box[3]), fill="#ffb24d", width=7)
    elif label == "dent":
        box = (354, 270, 396, 312)
        draw.ellipse(box, fill="#d88a3d", outline="#ffd18c", width=4)
        draw.ellipse((363, 278, 388, 303), fill="#586772")
    elif label == "misalignment":
        box = (424, 174, 478, 236)
        draw.rectangle(box, outline="#ffb24d", width=6)
        draw.line((416, 166, 486, 244), fill="#ffb24d", width=3)
    elif label == "solder_bridge":
        box = (322, 222, 354, 254)
        draw.line((332, 222, 350, 254), fill="#ffb24d", width=8)
        draw.ellipse((320, 218, 340, 238), fill="#e5bd75")
    else:
        return {"class": "pass", "x": 0, "y": 0, "width": 0, "height": 0}
    return {
        "class": label,
        "x": box[0],
        "y": box[1],
        "width": box[2] - box[0],
        "height": box[3] - box[1],
    }


def generate_samples(output_dir: Path = IMAGE_DIR, count: int = 15) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir.parent / "ground_truth.json"
    previous_samples = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else []
    rng = random.Random(20250308)
    samples: list[dict[str, object]] = []
    for index in range(count):
        label = LABELS[index % len(LABELS)]
        part = "pcb" if label == "solder_bridge" or index % 3 == 1 else "cnc_plate"
        image = Image.new("RGB", (640, 480), "#18252d")
        draw = ImageDraw.Draw(image)
        # A restrained gradient-like factory background and inspection surface.
        for y in range(480):
            tone = 24 + int(13 * y / 480)
            draw.line((0, y, 640, y), fill=(tone, tone + 10, tone + 15))
        if part == "cnc_plate":
            _plate(draw, rng)
        else:
            _pcb(draw)
        bbox = _defect(draw, label)
        draw.text((24, 22), f"LINE 04   /   LOT Q{index + 1:03d}", fill="#b9c9cf")
        draw.text((24, 447), f"{part.replace('_', ' ').upper()}   •   STATION 02", fill="#91a4ad")
        file_name = f"part_{index + 1:02d}_{part}_{label}.png"
        image_path = output_dir / file_name
        image.filter(ImageFilter.GaussianBlur(radius=0.15)).save(image_path, optimize=True)
        samples.append(
            {
                "id": f"Q{index + 1:03d}",
                "file": file_name,
                "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "part": part,
                "ground_truth": bbox,
                "lot": f"LOT-{2025 + index // 10}-{index + 1:03d}",
            }
        )
    current_files = {str(sample["file"]) for sample in samples}
    for previous in previous_samples:
        old_file = previous.get("file")
        if isinstance(old_file, str) and Path(old_file).name == old_file and old_file not in current_files:
            (output_dir / old_file).unlink(missing_ok=True)
    metadata_path.write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    return samples


if __name__ == "__main__":
    generated = generate_samples()
    print(f"Generated {len(generated)} inspection images in {IMAGE_DIR}")
