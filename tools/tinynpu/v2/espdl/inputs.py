"""Reproducible host inputs for individual ESP-DL models, in native NHWC order.

Geometry and LUT follow esp-dl/vision/image/dl_image_{preprocessor,process,
norm_quant}. JPEG decoding uses Pillow. Tasks requiring another detector or
facial landmarks use an explicitly labelled standalone crop instead.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

SAMPLES = {
    "coco_detect": "yolo11_detect/main/bus.jpg",
    "cat_detect": "cat_detect/main/cat.jpg",
    "dog_detect": "dog_detect/main/dog.jpg",
    "hand_detect": "hand_detect/main/hand.jpg",
    "hand_gesture_recognition": "hand_gesture_recognition/gestures/gesture.jpg",
    "human_face_detect": "human_face_detect/main/human_face.jpg",
    "human_face_recognition": "human_face_recognition/faces/bill1.jpg",
    "imagenet_cls": "mobilenetv2_cls/main/cat.jpg",
    "person_reid": "person_reid/persons/hrx1.jpg",
    "pedestrian_detect": "pedestrian_detect/main/pedestrian.jpg",
    "pp_ocr_v6": "pp_ocr_v6/main/pp_ocr_v6.jpg",
}

OCR_CROP = (456, 418, 600, 456)


def _ocr_pixels(rgb, h, rw):
    """Half-pixel bilinear sampling and BGR ordering for PP-OCR."""
    sh, sw = rgb.shape[:2]

    def samples(size, target):
        src = (np.arange(target, dtype=np.float32) + np.float32(0.5)) * np.float32(
            size / target
        ) - np.float32(0.5)
        low = np.floor(src)
        return low.astype(int).clip(0, size - 1), (low.astype(int) + 1).clip(0, size - 1), src - low

    x0, x1, wx = samples(sw, rw)
    y0, y1, wy = samples(sh, h)
    wx, wy = wx[None, :, None], wy[:, None, None]
    bgr = rgb[..., ::-1]
    return (
        (1 - wx) * (1 - wy) * bgr[y0[:, None], x0]
        + wx * (1 - wy) * bgr[y0[:, None], x1]
        + (1 - wx) * wy * bgr[y1[:, None], x0]
        + wx * wy * bgr[y1[:, None], x1]
    )


def _ocr_line(rgb, h, w, exp, dtype=np.int8):
    """Mirror pp_ocr_v6_image_preprocessor.cpp resize_norm_img_impl on one text crop."""
    sh, sw = rgb.shape[:2]
    rw = max(1, min(w, int(np.ceil(np.float32(h) * np.float32(sw / sh)))))
    normalized = (_ocr_pixels(rgb, h, rw).clip(0, 255) / 255 - 0.5) / 0.5
    out = np.zeros((1, h, w, 3), dtype)
    limits = np.iinfo(dtype)
    out[0, :, :rw] = np.rint(normalized * np.float32(2.0**-exp)).clip(limits.min, limits.max)
    return out, rw


def _resize(rgb, h, w, letterbox):
    sh, sw = rgb.shape[:2]
    rh, rw = h, w
    if letterbox:
        sx, sy = np.float32(w / sw), np.float32(h / sh)
        if sx < sy:
            rh = int(sx * np.float32(sh))
        else:
            rw = int(sy * np.float32(sw))
    if rh < 1 or rw < 1:
        raise ValueError("Empty resized image")
    # ImageTransformer::build_xy_map uses truncation, without half-pixel offsets.
    y = (np.arange(rh, dtype=np.float32) * np.float32(sh / rh)).astype(np.int32).clip(0, sh - 1)
    x = (np.arange(rw, dtype=np.float32) * np.float32(sw / rw)).astype(np.int32).clip(0, sw - 1)
    left, top = (w - rw) // 2, (h - rh) // 2
    dst = np.full((h, w, 3), 114, np.uint8)
    dst[top : top + rh, left : left + rw] = rgb[y[:, None], x]
    return dst, [top, h - rh - top, left, w - rw - left]


def _norm_quant(pixels, mean, std, exp, target):
    # NormQuant's per-channel FP32 lookup table, then dl::quantize.
    levels = np.arange(256, dtype=np.float32)[:, None]
    values = (levels - np.asarray(mean, np.float32)) * (np.float32(1) / np.asarray(std, np.float32))
    values *= np.float32(2.0**-exp)
    # dl_define_private.hpp selects ties-to-even on P4 and floor(x+.5) on S3.
    rounded = np.rint(values) if target == "p4" else np.floor(values + np.float32(0.5))
    lut = rounded.clip(-128, 127).astype(np.int8)
    return np.ascontiguousarray(lut[pixels, np.arange(3)][None])


def example(path: Path, g, root: Path) -> tuple[np.ndarray, dict]:
    path = Path(path)
    component = path.parents[2].name
    target = path.parent.name
    if component not in SAMPLES or target not in ("p4", "s3"):
        raise ValueError(f"No verified example preprocessing for {path}")
    (name,) = g.inputs
    batch, h, w, channels = g.shapes[name]
    (exp,) = g.exponents[name]
    if batch != 1 or channels != 3 or g.dtypes[name] != "int8" or not -30 <= exp <= 30:
        raise ValueError(f"Expected one per-tensor INT8 NHWC image for {name}")
    source = "examples/" + SAMPLES[component]
    jpeg = (Path(root) / source).read_bytes()
    with Image.open(BytesIO(jpeg)) as image:
        rgb = np.asarray(image.convert("RGB"))
    sh, sw = rgb.shape[:2]
    if component == "pp_ocr_v6":
        if (path.stem, target, sh, sw, h, w) != ("pp_ocr_v6_rec_s8", "p4", 1170, 750, 48, 320):
            raise ValueError(
                "Only the 48x320 INT8 recognizer and original shipping-label image are supported"
            )
        # Axis-aligned crop of the printed line 示例分区B, without the text detector.
        x0, y0, x1, y1 = OCR_CROP
        result, rw = _ocr_line(rgb[y0:y1, x0:x1], h, w, exp)
        return result, {
            "source": source,
            "sha256": sha256(jpeg).hexdigest(),
            "decoder": "Pillow " + pillow_version,
            "input_sha256": sha256(result.tobytes()).hexdigest(),
            "source_hw": [sh, sw],
            "shape": list(result.shape),
            "crop_xyxy": [x0, y0, x1, y1],
            "crop_note": "manual single-line crop, no detector or perspective warp",
            "preprocess": "half-pixel bilinear, (v/255-0.5)/0.5, quantize, right-pad with code zero",
            "channels": "BGR",
            "exponent": int(exp),
            "rounding": "ties_to_even",
            "border_tblr": [0, 0, 0, w - rw],
        }
    mean, std = [0.0] * 3, [1.0] * 3
    letterbox = component == "coco_detect" or path.stem.startswith("espdet_pico_")
    bgr = False
    crop_for = None
    if letterbox:
        std = [255.0] * 3
    elif component == "human_face_detect":
        bgr = True
        if "_mnp_" in path.stem:
            crop_for = "MSR candidate"
        elif "_msr_" not in path.stem:
            raise ValueError(path)
    elif component == "human_face_recognition":
        mean = std = [127.5] * 3
        bgr = True
        crop_for = "five-point face alignment"
    elif component in ("imagenet_cls", "hand_gesture_recognition", "person_reid"):
        mean = [123.675, 116.28, 103.53]
        std = [58.395, 57.12, 57.375]
        crop_for = {"person_reid": "pedestrian box", "hand_gesture_recognition": "hand box"}.get(component)
    elif component != "pedestrian_detect":
        raise ValueError(path)
    crop = [0, 0, sw, sh]
    if crop_for:
        ch, cw = min(sh, sw * h // w), min(sw, sh * w // h)
        y, x = (sh - ch) // 2, (sw - cw) // 2
        crop = [x, y, x + cw, y + ch]
        rgb = rgb[y : y + ch, x : x + cw]
    pixels, border = _resize(rgb, h, w, letterbox)
    if bgr:
        pixels = pixels[..., ::-1]
    result = _norm_quant(pixels, mean, std, exp, target)
    return result, {
        "source": source,
        "sha256": sha256(jpeg).hexdigest(),
        "decoder": "Pillow " + pillow_version,
        "input_sha256": sha256(result.tobytes()).hexdigest(),
        "source_hw": [sh, sw],
        "shape": list(result.shape),
        "crop_xyxy": crop,
        "crop_note": f"standalone center crop replacing {crop_for}" if crop_for else "full image",
        "preprocess": "nearest top-left, float32 normalization and exponent quantization",
        "letterbox": letterbox,
        "pad_value": 114 if letterbox else None,
        "border_tblr": border,
        "channels": "BGR" if bgr else "RGB",
        "mean": mean,
        "std": std,
        "exponent": int(exp),
        "rounding": "ties_to_even" if target == "p4" else "floor(x+0.5)",
    }
