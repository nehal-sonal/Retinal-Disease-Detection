"""Project-relative paths (no absolute paths anywhere)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

YOLO_WEIGHTS = PROJECT_ROOT / "models" / "yolo" / "best.pt"
CLASSIFIER_WEIGHTS = PROJECT_ROOT / "models" / "classifier" / "best_model.pth"
CLASSIFIER_CLASSES = PROJECT_ROOT / "models" / "classifier" / "class_names.json"
PERFORMANCE_DIR = PROJECT_ROOT / "assets" / "performance"
