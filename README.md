# Retinal Disease Classification & Lesion Detection (Integrated Application)

## Overview
An end-to-end Streamlit web application for automated screening of retinal fundus images, developed by **Nehal**. Uploading a single fundus image provides:

1. **Disease classification** – Predicts Normal, Cataract, Glaucoma, or Diabetic Retinopathy with confidence scores and full class probability distributions using EfficientNet-B0.
2. **Grad-CAM explainability** – Generates visual activation heatmaps highlighting the retinal regions driving the classification decision.
3. **Lesion detection** – Localizes Microaneurysms, Haemorrhages, Hard Exudates, and Soft Exudates with bounding boxes using YOLOv8s.
4. **Integrated diagnostic summary** – Combines classification and lesion detection outputs into a unified screening report.

> Educational prototype — **not a clinical diagnostic device**.

## Architecture

```
USER -> Streamlit UI (app.py)
          |  uploaded fundus image
          v
     src/pipeline/pipeline.py  (run_pipeline)
          |-----------------------------|
          v                             v
   YOLOv8s lesion detector       EfficientNet-B0 classifier (+ Grad-CAM)
   (src/yolo/detector.py)        (src/classifier/inference.py)
          |                             |
          '-------------- merged PipelineResult --------------'
                              |
                              v
                 Streamlit UI shows final results
```

**Design decision:** Both models run in parallel on the *full uploaded image* and their outputs are merged, rather than chaining YOLO crops into the classifier. The classifier was trained on whole fundus images (cataract, diabetic retinopathy, glaucoma, and normal), whereas the YOLOv8 detector was trained on the IDRiD dataset to locate localized micro-lesions. Passing cropped lesions into the whole-image classifier would produce out-of-distribution inputs. Each pipeline stage runs independently—if one model fails or weights are missing, the other still completes and displays its results cleanly.

## Installation
Requires Python 3.10+ (tested on 3.12).

```bash
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
CPU is sufficient; a GPU is used automatically if PyTorch detects one.

## Usage
1. Run `streamlit run app.py` and open the shown URL (normally https://retinal-disease-detection-nehalsonal.streamlit.app/).
2. Upload a JPG/PNG fundus image.
3. (Optional) In the sidebar adjust the lesion-detection confidence threshold or disable Grad-CAM.
4. Click **Analyze Image**.
5. Read the predicted class, confidence, lesion counts, Grad-CAM and YOLO overlay. Expand "Model performance" for training metrics.

## Project Structure
```text
Retinal-Disease-Detection/
├── app.py                        # Main Streamlit web application entry point
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── notebooks/
│   └── data_preprocessing.ipynb  # Dataset curation, resizing, and train/val/test split pipeline
├── models/
│   ├── yolo/best.pt              # Trained YOLOv8s lesion detection weights
│   └── classifier/
│       ├── best_model.pth        # Trained EfficientNet-B0 classification weights
│       └── class_names.json      # Target disease class labels
├── src/
│   ├── paths.py                  # Project-relative path configurations
│   ├── yolo/detector.py          # YOLOv8 model loading and inference (imgsz 1280)
│   ├── classifier/inference.py   # EfficientNet-B0 loading, inference, and Grad-CAM generation
│   └── pipeline/pipeline.py      # Dual-model orchestration, error handling, and result merging
└── assets/performance/           # Evaluation confusion matrices and training curves
 
## Models
| Component | Architecture & Specs | Performance | Weights File |
|---|---|---|---|
| Disease Classifier | EfficientNet-B0 (224×224 RGB, ImageNet normalization) | Test Accuracy: **90.6%**, Macro-F1: **0.921** | `models/classifier/best_model.pth` |
| Lesion Detector | YOLOv8s (1280px input resolution, trained on IDRiD) | Val mAP@50: **~31%**, Precision: **48.9%**, Recall: **33.1%** | `models/yolo/best.pt` |

## System Implementation
- **Data Preprocessing (`notebooks/data_preprocessing.ipynb`):** Curated and standardized multi-source retinal fundus datasets (IDRiD and Retinal Disease datasets), handling image resizing, normalization, and stratified train/validation/test splits.
- **Classification & Explainability (`src/classifier/inference.py`):** Built on EfficientNet-B0 with lazy cached model loading, PIL image inference, and Grad-CAM visual heatmaps highlighting key pathological regions.
- **Lesion Detection (`src/yolo/detector.py`):** Powered by Ultralytics YOLOv8s running inference at 1280px resolution, returning structured `Detection` bounding boxes, confidence scores, and annotated overlays.
- **Frontend Interface (`app.py`):** Interactive Streamlit dashboard featuring image upload validation, adjustable lesion confidence thresholds, optional Grad-CAM toggles, per-stage error handling, and automatic state resets on new uploads.

### Conflicts / files intentionally left out
- An earlier experimental **Keras MobileNetV2 disease classifier** (73% val accuracy) was also evaluated. It duplicates the primary EfficientNet-B0 classifier, which is stronger (90.6% test accuracy) and PyTorch-based, so it was **not** included (this also avoids a TensorFlow dependency).
- `YOLOv8_Lesions/weights/last.pt` was a **0-byte file** and was dropped; `best.pt` is the correct inference checkpoint.
- Training-only artefacts (Notebook, YOLO training batches/curves other than the three plots in `assets/`) were left out.

## Testing Performed
Tested on Python 3.12 (CPU environment; PyTorch 2.14, Ultralytics 8.4, Streamlit 1.65):
- Verified clean model loading from project-relative paths.
- Validated end-to-end pipeline execution on sample fundus imagery (`scikit-image` retina sample) across classification, Grad-CAM generation, and lesion detection.
- Tested Streamlit UI states including initial load, image upload, inference execution, and live server health checks (`HTTP 200`).
- Verified fault tolerance against corrupt files, undersized images, RGBA inputs, and missing model weights.

## Limitations
- The disease classifier and lesion detector were trained on separate datasets with different label distributions, so their outputs serve as complementary screening signals rather than a single unified diagnostic score.
- The YOLOv8 lesion detector is an early-stage prototype (val mAP@50 ~31%) and may miss subtle lesions or produce false positives depending on the confidence threshold.
- Currently benchmarked primarily on CPU environments.

## Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the venv and run `pip install -r requirements.txt` from the project folder |
| "weights not found" message | Make sure `models/yolo/best.pt` and `models/classifier/best_model.pth` + `class_names.json` exist |
| `streamlit` command not found | `python -m streamlit run app.py` |
| First analysis is slow | Models load once, later runs are faster; CPU inference of a large image takes a few seconds |
| Port in use | `streamlit run app.py --server.port 8502` |
| No lesions shown | Lower the confidence threshold in the sidebar |
