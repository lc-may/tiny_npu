"""Image fixtures for ESP-DL YOLO and PP-OCR models with host operations."""

from pathlib import Path

import numpy as np
from PIL import Image

from .inputs import OCR_CROP, SAMPLES, _norm_quant, _ocr_line, _ocr_pixels, _resize

_IMAGES = {
    "coco_detect": SAMPLES["coco_detect"],
    "coco_pose": "yolo11_pose/main/bus.jpg",
    "coco_seg": "yolo11_seg/main/bus.jpg",
    "yolo26": SAMPLES["coco_detect"],
    "pp_ocr_v6": SAMPLES["pp_ocr_v6"],
}


def _ocr_detector(rgb, h, w):
    """Mirror pp_ocr_v6::Det::run and bilinear_letterbox_top_left."""
    sh, sw = rgb.shape[:2]
    scale = min(np.float32(w / sw), np.float32(h / sh))
    rw = min(w, max(1, int(np.float32(sw) * scale + 0.5)))
    rh = min(h, max(1, int(np.float32(sh) * scale + 0.5)))
    bgr = np.full((h, w, 3), 127, np.uint8)
    bgr[:rh, :rw] = (_ocr_pixels(rgb, rh, rw) + 0.5).clip(0, 255)
    return bgr


def example(path: Path, g, root: Path) -> dict[str, np.ndarray]:
    """Prepare one quantized NHWC image from the local ESP-DL examples tree."""
    path = Path(path)
    component, target = path.parents[2].name, path.parent.name
    if component not in _IMAGES or target not in ("p4", "s3"):
        raise ValueError(f"No image fixture for {path}")
    (name,) = g.inputs
    batch, h, w, channels = g.shapes[name]
    (exp,) = g.exponents[name]
    if batch != 1 or channels != 3 or not -30 <= exp <= 30:
        raise ValueError(f"Invalid NHWC image input {name}")
    with Image.open(Path(root) / "examples" / _IMAGES[component]) as image:
        rgb = np.asarray(image.convert("RGB"))
    if component == "pp_ocr_v6" and path.stem.startswith("pp_ocr_v6_rec_"):
        # Use the same standalone text line as the INT8 regression.
        if rgb.shape[:2] != (1170, 750) or (h, w) not in ((48, 320), (48, 640)):
            raise ValueError("Unexpected PP-OCR text crop dimensions")
        if g.dtypes[name] not in ("int16", "int8") or target != "p4":
            raise ValueError("Expected a P4 INT8 or INT16 recognizer")
        x0, y0, x1, y1 = OCR_CROP
        return {name: _ocr_line(rgb[y0:y1, x0:x1], h, w, exp, g.dtypes[name])[0]}
    if g.dtypes[name] != "int8":
        raise ValueError(f"Expected an INT8 detector input for {name}")
    if component == "pp_ocr_v6":
        pixels = _ocr_detector(rgb, h, w)
        mean, std = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
    else:
        pixels, _ = _resize(rgb, h, w, letterbox=True)
        mean, std = [0.0] * 3, [255.0] * 3
    return {name: _norm_quant(pixels, mean, std, exp, target)}
