"""
Retinal Disease Classification - integrated application.
Developed by Nehal Sonal.

Streamlit UI -> YOLO lesion detection
             -> disease classifier + Grad-CAM
Run with:  streamlit run app.py
"""
import streamlit as st

from src.paths import PERFORMANCE_DIR
from src.pipeline.pipeline import open_image, run_pipeline

DISPLAY = {
    "normal": "Normal",
    "cataract": "Cataract",
    "glaucoma": "Glaucoma",
    "diabetic_retinopathy": "Diabetic Retinopathy",
}
LESION_NAMES = {
    "MA": "Microaneurysms", "HE": "Haemorrhages",
    "EX": "Hard Exudates", "SE": "Soft Exudates",
}


def nice(label: str) -> str:
    return DISPLAY.get(label, label.replace("_", " ").title())


# --- Page Configuration ---
st.set_page_config(
    page_title="Retinal Disease classification",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Sidebar ---
with st.sidebar:
    st.title("👁️ About this Tool")
    st.markdown("""
    This application is an educational prototype that combines two deep-learning models
    for retinal fundus images:

    - **Disease classifier** (EfficientNet-B0) with Grad-CAM explainability
    - **Lesion detector** (YOLOv8s) locating retinal lesions

    **Supported Classes:**
    - ✅ Normal
    - 👁️ Cataract
    - ⚠️ Glaucoma
    - 🩸 Diabetic Retinopathy

    **Detectable lesions:** Microaneurysms, Haemorrhages, Hard & Soft Exudates
    """)
    st.divider()
    conf_thr = st.slider("Lesion detection confidence threshold", 0.05, 0.90, 0.25, 0.05,
                         help="Lower values show more (but less certain) lesion boxes.")
    show_cam = st.checkbox("Generate Grad-CAM heatmap", value=True)

# --- Main App ---
st.title("Retinal Disease classification")
st.subheader("Upload a fundus image for rapid screening, lesion detection and Grad-CAM explainability.")

st.warning("**Disclaimer:** This AI is a screening tool that helps doctors identify potentially abnormal "
           "retinal images. It is not a diagnostic device. Only a qualified medical professional can "
           "confirm a diagnosis.")

# --- File Uploader ---
st.write("### 1. Upload Image")
uploaded_file = st.file_uploader("Choose a fundus image...", type=["jpg", "jpeg", "png"],
                                 help="Drag and drop a retinal image here.")

if uploaded_file is None:
    st.session_state.pop("result", None)
    st.session_state.pop("result_key", None)
    st.info("Upload a JPG or PNG fundus image to begin.")
else:
    try:
        image = open_image(uploaded_file)
    except ValueError as e:
        st.error(f"Could not read the image: {e} Please upload a valid JPG or PNG file.")
        image = None

    if image is not None:
        file_key = (uploaded_file.name, uploaded_file.size)
        if st.session_state.get("result_key") != file_key:  # new file -> drop stale results
            st.session_state.pop("result", None)

        st.write("### 2. Preview & Analysis")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(image, caption="Uploaded Image", width="stretch")
        with col2:
            st.write("Ready for screening. Click the button below to start the ML pipeline.")
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                with st.spinner("Detecting lesions, classifying and generating Grad-CAM..."):
                    st.session_state["result"] = run_pipeline(image, conf=conf_thr,
                                                              with_gradcam=show_cam)
                    st.session_state["result_key"] = file_key

# --- Results Section ---
res = st.session_state.get("result")
if res is not None:
    st.divider()
    st.write("### 3. Screening Results")

    for stage, msg in res.errors.items():
        (st.warning if stage == "gradcam" else st.error)(f"**{stage.upper()}**: {msg}")

    # Classifier
    if res.prediction is not None:
        m1, m2 = st.columns(2)
        with m1:
            st.metric(label="Predicted Class", value=nice(res.prediction))
        with m2:
            st.metric(label="Confidence Score", value=f"{res.confidence:.1%}")
            st.progress(float(res.confidence))
        with st.expander("All class probabilities"):
            for k, v in sorted(res.probabilities.items(), key=lambda kv: -kv[1]):
                st.write(f"{nice(k)}: {v:.1%}")
                st.progress(float(v))

    # YOLO
    st.write("#### Lesion Detection (YOLOv8)")
    if res.annotated is not None:
        if res.detections:
            st.write("Detected lesions: " + ", ".join(
                f"**{LESION_NAMES.get(k, k)}**: {n}" for k, n in sorted(res.lesion_counts.items())))
        else:
            st.info("No lesions detected at the current confidence threshold. "
                    "Try lowering the threshold in the sidebar.")
        st.caption("Note: the lesion detector is a prototype (validation mAP@50 ≈ 31%); "
                   "boxes may be missed or spurious.")

    # Images
    st.write("#### Explainability (Grad-CAM) & Detections")
    st.write("The heatmap highlights the areas the classifier focused on (red = high importance). "
             "The detection view shows the lesions localised by YOLO.")
    i1, i2, i3 = st.columns(3)
    with i1:
        st.image(res.original, caption="Original Image", width="stretch")
    with i2:
        if res.heatmap is not None:
            st.image(res.heatmap, caption="Grad-CAM Heatmap", width="stretch")
        else:
            st.caption("Grad-CAM not available.")
    with i3:
        if res.annotated is not None:
            st.image(res.annotated, caption="YOLO Lesion Detections", width="stretch")
        else:
            st.caption("Lesion detection not available.")

    # Combined summary
    if res.prediction is not None and res.annotated is not None:
        n = len(res.detections)
        st.success(f"**Integrated summary:** classifier predicts **{nice(res.prediction)}** "
                   f"({res.confidence:.1%}); YOLO found **{n}** lesion(s).")

# --- Model performance ---
with st.expander("Model performance (from training)"):
    for fname, cap in [("classifier_confusion_matrix.png", "Classifier - test confusion matrix"),
                       ("yolo_confusion_matrix.png", "YOLO - normalised confusion matrix"),
                       ("yolo_training_results.png", "YOLO - training curves")]:
        p = PERFORMANCE_DIR / fname
        if p.is_file():
            st.image(str(p), caption=cap)
