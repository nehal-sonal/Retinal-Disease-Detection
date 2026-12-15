"""
Integration layer: runs both models on ONE uploaded fundus image.

Why parallel rather than YOLO -> crop -> classifier:
  Classifier was trained on WHOLE fundus images (cataract / DR /
  glaucoma / normal); YOLO finds small lesions (MA, HE, EX, SE).
  Feeding lesion crops to the classifier would be out-of-distribution. So the
  full image goes to the classifier, the full image goes to YOLO, and the
  results are merged into one report.
"""
from dataclasses import dataclass, field
from typing import List, Optional

from PIL import Image, UnidentifiedImageError

from src.classifier import inference as clf
from src.yolo import detector as yolo

MAX_SIDE = 4000  # guard against absurdly large uploads


@dataclass
class PipelineResult:
    original: Optional[Image.Image] = None
    # classifier
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: dict = field(default_factory=dict)
    heatmap: Optional[Image.Image] = None
    # yolo
    annotated: Optional[Image.Image] = None
    detections: List[yolo.Detection] = field(default_factory=list)
    lesion_counts: dict = field(default_factory=dict)
    # problems (stage -> message); a failed stage does not stop the other
    errors: dict = field(default_factory=dict)


def open_image(file_like) -> Image.Image:
    try:
        img = Image.open(file_like)
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("The file is not a valid image.") from e
    img = img.convert("RGB")
    if min(img.size) < 32:
        raise ValueError("The image is too small to analyse.")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def run_pipeline(image: Image.Image, conf: float = yolo.DEFAULT_CONF,
                 with_gradcam: bool = True) -> PipelineResult:
    res = PipelineResult(original=image)

    # Stage 1: YOLO lesion detection
    try:
        res.annotated, res.detections = yolo.detect(image, conf=conf)
        for d in res.detections:
            res.lesion_counts[d.label] = res.lesion_counts.get(d.label, 0) + 1
    except yolo.DetectorLoadError as e:
        res.errors["yolo"] = str(e)
    except Exception as e:  # noqa: BLE001
        res.errors["yolo"] = f"Lesion detection failed: {e}"

    # Stage 2: classifier
    try:
        res.prediction, res.confidence, res.probabilities = clf.predict(image)
        if with_gradcam:
            try:
                res.heatmap = clf.gradcam(image)
            except Exception as e:  # noqa: BLE001
                res.errors["gradcam"] = f"Grad-CAM unavailable: {e}"
    except clf.ClassifierLoadError as e:
        res.errors["classifier"] = str(e)
    except Exception as e:  # noqa: BLE001
        res.errors["classifier"] = f"Classification failed: {e}"

    return res
