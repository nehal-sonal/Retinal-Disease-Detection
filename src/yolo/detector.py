"""
YOLOv8s retinal lesion detector (IDRiD: Microaneurysms, Haemorrhages,
Hard Exudates, Soft Exudates).
Developed by Nehal Sonal.

Trained with imgsz=1280 (see args.yaml), so inference uses imgsz=1280.
Weights are loaded lazily and cached.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import List

from PIL import Image

from src.paths import YOLO_WEIGHTS

IMG_SIZE = 1280  # training resolution
DEFAULT_CONF = 0.25


class DetectorLoadError(RuntimeError):
    pass


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2) in original-image pixels


@lru_cache(maxsize=1)
def load_detector():
    if not YOLO_WEIGHTS.is_file():
        raise DetectorLoadError(f"YOLO weights not found: {YOLO_WEIGHTS}")
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise DetectorLoadError("The 'ultralytics' package is not installed "
                                "(pip install -r requirements.txt).") from e
    try:
        return YOLO(str(YOLO_WEIGHTS))
    except Exception as e:  # noqa: BLE001
        raise DetectorLoadError(f"Could not load YOLO weights: {e}") from e


def detect(image: Image.Image, conf: float = DEFAULT_CONF):
    """Returns (annotated PIL image, list[Detection])."""
    model = load_detector()
    image = image.convert("RGB")
    result = model.predict(image, imgsz=IMG_SIZE, conf=conf, verbose=False)[0]
    names = result.names
    dets: List[Detection] = [
        Detection(names[int(c)], float(s), tuple(float(v) for v in b))
        for b, s, c in zip(result.boxes.xyxy.tolist(),
                           result.boxes.conf.tolist(),
                           result.boxes.cls.tolist())
    ]
    annotated = Image.fromarray(result.plot()[:, :, ::-1])  # BGR -> RGB
    return annotated, dets
