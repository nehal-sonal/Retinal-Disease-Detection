"""
Retinal disease classifier (EfficientNet-B0, 4 classes).

The architecture, preprocessing (224x224 resize + ImageNet normalisation) and
prediction logic are identical to original inference.py. Changes made
for integration only:
  * paths are project-relative,
  * the model is loaded lazily (and cached) instead of at import time,
  * predict() accepts a PIL image (the original took a file path),
  * an optional Grad-CAM function replaces the UI's former mock heatmap.
"""
import json
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from src.paths import CLASSIFIER_CLASSES, CLASSIFIER_WEIGHTS

IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_TF = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ClassifierLoadError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_classifier():
    """Return (model, class_names). Raises ClassifierLoadError with a clear message."""
    for p in (CLASSIFIER_WEIGHTS, CLASSIFIER_CLASSES):
        if not p.is_file():
            raise ClassifierLoadError(f"Classifier file not found: {p}")
    try:
        with open(CLASSIFIER_CLASSES, encoding="utf-8") as f:
            class_names = json.load(f)
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
        model.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE))
        model.to(DEVICE).eval()
    except Exception as e:  # noqa: BLE001
        raise ClassifierLoadError(f"Could not load classifier weights: {e}") from e
    return model, class_names


def predict(image: Image.Image):
    """Returns (label, confidence, {class: probability})."""
    model, class_names = load_classifier()
    x = _TF(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    idx = probs.argmax().item()
    return (
        class_names[idx],
        probs[idx].item(),
        {c: round(p.item(), 4) for c, p in zip(class_names, probs)},
    )


def gradcam(image: Image.Image, alpha: float = 0.45) -> Image.Image:
    """Real Grad-CAM (last conv block of EfficientNet-B0) blended over the image,
    for the predicted class. Returned at the original image size."""
    import cv2

    model, _ = load_classifier()
    image = image.convert("RGB")
    x = _TF(image).unsqueeze(0).to(DEVICE)

    store = {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        model.zero_grad()
        with torch.enable_grad():
            out = model(x)
            out[0, out.argmax(dim=1).item()].backward()
        w = store["grad"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * store["act"]).sum(dim=1))[0].detach().cpu().numpy()
    finally:
        h1.remove()
        h2.remove()
        model.zero_grad()

    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    W, H = image.size
    cam = cv2.resize(cam, (W, H))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    blended = (1 - alpha) * np.asarray(image, dtype=np.float32) + alpha * heat.astype(np.float32)
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))
