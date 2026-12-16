
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"

sys.path.insert(0, str(PROJECT_DIR))
import pcb_pipeline

DATASET_ROOT = Path(__file__).resolve().parent / "demo_data"
TEMPLATES_DIR = DATASET_ROOT / "PCB_USED"
IMAGES_DIR = DATASET_ROOT / "images"

st.set_page_config(
    page_title="PCB Vision Lab | Intelligent Inspection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# VISUAL DESIGN
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}
.stApp {
    background: #080d16;
    color: #e8edf5;
}
[data-testid="stSidebar"] {
    background: #0d1522;
    border-right: 1px solid #1e2b3d;
}
.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}
h1, h2, h3 {
    color: #f3f6fb;
    letter-spacing: -0.7px;
}
.eyebrow {
    color: #38d9c2;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.hero {
    background: linear-gradient(120deg, #101e2e 0%, #102b35 55%, #10202c 100%);
    border: 1px solid #244354;
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 22px;
}
.hero h1 {
    font-size: 2.35rem;
    margin: 8px 0 5px 0;
    font-weight: 800;
}
.hero p {
    color: #a9bacb;
    margin-bottom: 0;
    font-size: 0.98rem;
}
.metric-card {
    background: #101a29;
    border: 1px solid #223349;
    border-radius: 13px;
    padding: 17px 19px;
    min-height: 105px;
}
.metric-label {
    color: #91a4b9;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.metric-value {
    color: #f3f7fb;
    font-size: 1.8rem;
    font-weight: 800;
    margin-top: 5px;
}
.panel {
    background: #101a29;
    border: 1px solid #223349;
    border-radius: 14px;
    padding: 18px;
}
.small-note {
    color: #91a4b9;
    font-size: 0.82rem;
}
.stage-number {
    color: #38d9c2;
    font-family: 'DM Mono', monospace;
}
div[data-testid="stMetric"] {
    background: #101a29;
    border: 1px solid #223349;
    padding: 14px;
    border-radius: 12px;
}
.stButton > button {
    border-radius: 9px;
    border: 1px solid #2d756f;
    background: #123d40;
    color: #eafffb;
    font-weight: 700;
}
.stButton > button:hover {
    border-color: #38d9c2;
    color: white;
}
hr {
    border-color: #223349;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    rf = joblib.load(MODELS_DIR / "random_forest_t10_bg.joblib")
    knn = joblib.load(MODELS_DIR / "knn_t10_bg.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler_t10_bg.joblib")
    return rf, knn, scaler

@st.cache_data
def get_samples():
    samples = []
    categories = [
        "Missing_hole", "Mouse_bite", "Open_circuit",
        "Short", "Spur", "Spurious_copper"
    ]
    for category in categories:
        folder = IMAGES_DIR / category
        if folder.exists():
            samples.extend(
                (category, p.name)
                for p in sorted(folder.glob("*.jpg"))
            )
    return samples

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image

def make_annotated_image(image, detections):
    output = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection["box"])
        label = detection["label"]
        confidence = float(detection["conf"])

        color = (55, 220, 190) if label != "background" else (140, 140, 140)
        if label == "background":
            continue

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
        text = f"{label.replace('_', ' ')} | {confidence:.2f}"
        cv2.putText(
            output, text, (x1, max(25, y1 - 9)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2,
            cv2.LINE_AA
        )
    return output

def metric_card(label, value):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        </div>""",
        unsafe_allow_html=True
    )

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔬 PCB VISION LAB")
    st.markdown('<div class="eyebrow">DIGITAL IMAGE PROCESSING</div>',
                unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Inspection Overview",
            "Image Processing Lab",
            "Segmentation Laboratory",
            "Feature Analysis",
            "Experimental Results"
        ],
        label_visibility="visible"
    )

    st.divider()
    st.markdown("**INSPECTION CONFIGURATION**")

    samples = get_samples()
    if not samples:
        st.error("Dataset images were not found.")
        st.stop()

    sample_labels = [
        f"{category.replace('_', ' ')}  /  {filename}"
        for category, filename in samples
    ]

    selected_index = st.selectbox(
        "PCB test image",
        range(len(samples)),
        format_func=lambda i: sample_labels[i]
    )

    segmentation_method = st.selectbox(
        "Segmentation method",
        ["reconstruction", "baseline"],
        format_func=lambda x: (
            "Improved · Reconstruction" if x == "reconstruction"
            else "Baseline · Fixed threshold"
        )
    )

    st.caption("Random Forest classifier · 674-dimensional feature vector")
    run_inspection = st.button("▶  RUN PCB INSPECTION", use_container_width=True)

# ---------------------------------------------------------
# RUN INSPECTION
# ---------------------------------------------------------
if run_inspection:
    try:
        rf, knn, scaler = load_models()
        category, filename = samples[selected_index]

        template_id = filename.split("_")[0]
        template_path = TEMPLATES_DIR / f"{template_id}.JPG"
        test_path = IMAGES_DIR / category / filename

        template = read_image(template_path)
        test = read_image(test_path)

        with st.spinner("Registering, segmenting and classifying PCB defects..."):
            result = pcb_pipeline.inspect_board_p(
                template,
                test,
                rf,
                scaler=None,
                segmentation_method=segmentation_method,
                min_thr=10,
                use_otsu=False,
                k_open=3,
                k_close=9
            )

        gray, denoised, enhanced = pcb_pipeline.preprocess_pcb(test)
        annotated = make_annotated_image(result["aligned"], result["detections"])

        st.session_state["inspection"] = {
            "result": result,
            "template": template,
            "test": test,
            "gray": gray,
            "denoised": denoised,
            "enhanced": enhanced,
            "annotated": annotated,
            "category": category,
            "filename": filename,
            "method": segmentation_method
        }
        st.session_state["stage"] = 0

    except Exception as error:
        st.error(f"Inspection failed: {error}")

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="eyebrow">INTELLIGENT PCB QUALITY CONTROL · SYSTEM 01</div>
    <h1>PCB Vision Lab</h1>
    <p>Image processing, defect segmentation and intelligent visual inspection.</p>
</div>
""", unsafe_allow_html=True)

data = st.session_state.get("inspection")

# ---------------------------------------------------------
# EMPTY STATE
# ---------------------------------------------------------
if data is None:
    st.markdown("### Inspection workstation")
    st.markdown(
        "Select a PCB sample and segmentation method from the sidebar, "
        "then run an inspection to explore the complete processing pipeline."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("PROCESSING", "ORB + RANSAC")
    with c2:
        metric_card("SEGMENTATION", "2 METHODS")
    with c3:
        metric_card("CLASSIFICATION", "RANDOM FOREST")

    st.markdown("")
    st.info("Your first inspection will populate the processing laboratories and detection analysis.")
    st.stop()

result = data["result"]
detections = result["detections"]
defect_detections = [
    d for d in detections if d["label"] != "background"
]
method_label = (
    "Spatially constrained reconstruction"
    if data["method"] == "reconstruction"
    else "Fixed threshold + morphology"
)

# ---------------------------------------------------------
# PAGE 1 — INSPECTION OVERVIEW
# ---------------------------------------------------------
if page == "Inspection Overview":
    st.markdown("### Inspection overview")
    st.caption(f"Sample: {data['filename']}  ·  Method: {method_label}")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("DEFECT DETECTIONS", len(defect_detections))
    with c2:
        metric_card("SEGMENTED PIXELS", f"{np.count_nonzero(result['mask']):,}")
    with c3:
        metric_card("VALID BOARD AREA", f"{np.count_nonzero(result['valid']) / result['valid'].size * 100:.1f}%")
    with c4:
        metric_card("SEGMENTATION", data["method"].upper())

    st.markdown("")
    left, right = st.columns([1.5, 1])

    with left:
        st.markdown("#### Annotated PCB inspection")
        st.image(
            cv2.cvtColor(data["annotated"], cv2.COLOR_BGR2RGB),
            use_container_width=True
        )

    with right:
        st.markdown("#### Detection summary")
        if defect_detections:
            table = pd.DataFrame([
                {
                    "Defect": d["label"].replace("_", " ").title(),
                    "Confidence": f"{d['conf']:.1%}",
                    "Area (px)": int(d["area"]),
                    "Centroid": str(tuple(round(float(v), 1) for v in d["centroid"]))
                }
                for d in defect_detections
            ])
            st.dataframe(table, use_container_width=True, hide_index=True)
        else:
            st.success("No non-background defects detected.")

    st.markdown("#### Processing outputs")
    a, b, c = st.columns(3)
    with a:
        st.image(result["aligned"], caption="Registered PCB", channels="BGR", use_container_width=True)
    with b:
        st.image(result["diff"], caption="Absolute difference map", use_container_width=True)
    with c:
        st.image(result["mask"], caption="Final segmentation mask", use_container_width=True)

# ---------------------------------------------------------
# PAGE 2 — IMAGE PROCESSING LAB
# ---------------------------------------------------------
elif page == "Image Processing Lab":
    st.markdown("### Image Processing Laboratory")
    st.caption("Explore the actual intermediate outputs generated by the inspection pipeline.")

    stages = [
        ("01 · Original image", data["test"], "BGR"),
        ("02 · Grayscale conversion", data["gray"], None),
        ("03 · Median denoising", data["denoised"], None),
        ("04 · CLAHE enhancement", data["enhanced"], None),
        ("05 · Registered PCB", result["aligned"], "BGR"),
        ("06 · Absolute difference", result["diff"], None),
        ("07 · Segmentation mask", result["mask"], None),
        ("08 · Classified detections", data["annotated"], "BGR")
    ]

    if "stage" not in st.session_state:
        st.session_state["stage"] = 0

    current = st.session_state["stage"]
    st.markdown(
        f'<div class="eyebrow">PROCESSING STAGE {current + 1:02d} / {len(stages):02d}</div>',
        unsafe_allow_html=True
    )

    stage_names = [s[0] for s in stages]
    selected_stage = st.select_slider(
        "Processing sequence",
        options=list(range(len(stages))),
        value=current,
        format_func=lambda i: stage_names[i]
    )
    st.session_state["stage"] = selected_stage

    stage_name, stage_image, color_mode = stages[selected_stage]
    st.markdown(f"#### {stage_name}")

    if color_mode == "BGR":
        st.image(cv2.cvtColor(stage_image, cv2.COLOR_BGR2RGB), use_container_width=True)
    else:
        st.image(stage_image, use_container_width=True)

    previous_col, next_col, _ = st.columns([1, 1, 4])
    with previous_col:
        if st.button("← Previous", disabled=selected_stage == 0, use_container_width=True):
            st.session_state["stage"] = selected_stage - 1
            st.rerun()
    with next_col:
        if st.button("Next Stage →", disabled=selected_stage == len(stages) - 1, use_container_width=True):
            st.session_state["stage"] = selected_stage + 1
            st.rerun()

    explanations = [
        "The original test PCB image before processing.",
        "Convert the color image into a single-channel intensity representation.",
        "Median filtering suppresses small noise while preserving many defect boundaries.",
        "CLAHE improves local contrast. It is used for feature detection during registration.",
        "ORB feature correspondences and RANSAC estimate the projective transformation to align the test board with its reference.",
        "Absolute grayscale difference highlights changes between the reference and registered PCB.",
        "The selected segmentation method produces a binary defect-candidate mask.",
        "Connected components are converted into regions, described by extracted features and classified."
    ]
    st.info(explanations[selected_stage])

# ---------------------------------------------------------
# PAGE 3 — SEGMENTATION LAB
# ---------------------------------------------------------
elif page == "Segmentation Laboratory":
    st.markdown("### Segmentation Laboratory")
    st.caption("Compare the segmentation output and inspect the connected components.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Difference image")
        st.image(result["diff"], use_container_width=True)
    with c2:
        st.markdown("#### Segmentation mask")
        st.image(result["mask"], use_container_width=True)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (result["mask"] > 0).astype(np.uint8), connectivity=8
    )

    component_rows = []
    component_view = cv2.cvtColor(result["mask"], cv2.COLOR_GRAY2BGR)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 30:
            continue
        cx, cy = centroids[i]
        component_rows.append({
            "Component": i,
            "Area (px)": int(area),
            "Width": int(w),
            "Height": int(h),
            "Aspect ratio": round(w / max(h, 1), 3),
            "Centroid X": round(cx, 1),
            "Centroid Y": round(cy, 1)
        })
        cv2.rectangle(component_view, (x, y), (x+w, y+h), (0, 255, 180), 2)

    st.markdown("#### Connected-component analysis")
    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card("RAW COMPONENTS", count - 1)
    with m2:
        metric_card("VALID COMPONENTS", len(component_rows))
    with m3:
        metric_card("FOREGROUND PIXELS", f"{np.count_nonzero(result['mask']):,}")

    st.image(component_view, caption="Connected-component bounding boxes", use_container_width=True)
    if component_rows:
        st.dataframe(pd.DataFrame(component_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No components passed the minimum display area.")

    st.markdown("#### Segmentation configuration")
    st.write(f"**Selected method:** {method_label}")
    if data["method"] == "baseline":
        st.write("Fixed threshold: 10 · Otsu: disabled · Opening: 3 × 3 · Closing: 9 × 9")
    else:
        st.write("Gamma: 0.7 · High threshold: 12 · Low threshold: 3 · Search radius: 10 · Opening: 3 × 3 · Closing: 9 × 9")

# ---------------------------------------------------------
# PAGE 4 — FEATURE ANALYSIS
# ---------------------------------------------------------
elif page == "Feature Analysis":
    st.markdown("### Feature Analysis & Classification")
    st.caption("Random Forest predictions generated from the extracted 674-dimensional feature representation.")

    groups = [
        ("HOG · Test image", 324),
        ("HOG · Difference image", 324),
        ("Local Binary Patterns", 10),
        ("Shape descriptors", 7),
        ("Change descriptors", 9)
    ]

    st.markdown("#### Feature vector composition")
    feature_df = pd.DataFrame(groups, columns=["Feature group", "Dimensions"])
    st.bar_chart(feature_df.set_index("Feature group"))
    st.dataframe(feature_df, use_container_width=True, hide_index=True)
    st.metric("Total feature dimensions", sum(x[1] for x in groups))

    st.markdown("#### Classified defect regions")
    if defect_detections:
        for i, d in enumerate(defect_detections, start=1):
            with st.expander(f"Detection {i} · {d['label'].replace('_', ' ').title()}"):
                x1, y1, x2, y2 = map(int, d["box"])
                st.write(f"**Predicted class:** {d['label'].replace('_', ' ').title()}")
                st.write(f"**Model confidence:** {d['conf']:.2%}")
                st.write(f"**Component area:** {d['area']} pixels")
                st.write(f"**Bounding box:** {(x1, y1, x2, y2)}")
                st.write(
                    "**Centroid:**",
                    tuple(round(float(v), 2) for v in d["centroid"])
                )
    else:
        st.info("No non-background detections are available for this inspection.")

# ---------------------------------------------------------
# PAGE 5 — EXPERIMENTAL RESULTS
# ---------------------------------------------------------
elif page == "Experimental Results":
    st.markdown("### Experimental Results")
    st.caption("Reference evaluation results from the 30-image comparison. These are separate from the currently selected single-image inspection.")

    st.markdown("#### Baseline vs reconstruction · IoU threshold 0.1")

    comparison = pd.DataFrame({
        "Metric": ["Precision", "Recall", "F1-score"],
        "Baseline": [82.2, 86.0, 84.1],
        "Reconstruction": [90.8, 99.2, 94.8]
    }).set_index("Metric")

    st.bar_chart(comparison)
    st.dataframe(comparison, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Baseline")
        st.metric("True positives", 111)
        st.metric("False positives", 24)
        st.metric("False negatives", 18)
        st.metric("Mean IoU", "0.210")
    with c2:
        st.markdown("#### Reconstruction")
        st.metric("True positives", 128)
        st.metric("False positives", 13)
        st.metric("False negatives", 1)
        st.metric("Mean IoU", "0.478")

    st.warning(
        "These are the previously reported 30-image validation figures at IoU 0.1. "
        "Confirm the matching and mean-IoU calculation before using them as final "
        "independent test-set claims. The stricter IoU 0.5 results are not displayed "
        "as the mean-IoU calculation still requires an audit."
    )

    st.markdown("#### Image-processing pipeline")
    st.write(
        "Preprocessing → ORB feature detection → feature matching → "
        "RANSAC registration → absolute difference → segmentation → "
        "connected components → feature extraction → Random Forest classification."
    )

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()
st.markdown(
    '<div class="small-note">PCB VISION LAB · DIGITAL IMAGE PROCESSING · '
    'CLASSICAL COMPUTER VISION + MACHINE LEARNING</div>',
    unsafe_allow_html=True
)
