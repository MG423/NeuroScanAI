"""
NeuroScan AI v2.0 — Production Clinical Platform
Brain MRI Tumor Detection & Analysis System
EfficientNetB0 · Grad-CAM · Monte Carlo Dropout · TTA
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────

import os
import io
import json
import logging
import datetime
import warnings
import traceback

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["KERAS_BACKEND"]         = "tensorflow"   # Keras 3: force TF backend

import numpy as np
import cv2
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from PIL import Image

# ReportLab for PDF generation
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, HRFlowable, KeepTogether
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4

# TensorFlow / Keras
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    st.error("TensorFlow not found. Please install: pip install tensorflow")


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

APP_VERSION = "2.0.0"
APP_TITLE   = "NeuroScan AI"
APP_SUBTITLE = "Clinical Brain MRI Analysis Platform"

IMG_SIZE     = (224, 224)
NUM_CLASSES  = 4
CLASS_NAMES  = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_NAMES_RAW = ["glioma", "meningioma", "notumor", "pituitary"]
GRADCAM_LAYER = "top_activation"
MC_SAMPLES   = 30
TTA_STEPS    = 10

MODEL_PATH   = os.environ.get("NEUROSCAN_MODEL_PATH", "final_neuroscan_model.keras")
FALLBACK_MODEL_PATH = "best_brain_tumor_model.keras"

# Clinical colour mapping
CLASS_COLORS = {
    "Glioma":      "#E53935",   # Red
    "Meningioma":  "#FB8C00",   # Orange
    "No Tumor":    "#43A047",   # Green
    "Pituitary":   "#1E88E5",   # Blue
}

RISK_MAP = {
    "Glioma":      ("HIGH",    "#E53935"),
    "Meningioma":  ("MEDIUM",  "#FB8C00"),
    "No Tumor":    ("LOW",     "#43A047"),
    "Pituitary":   ("MEDIUM",  "#1E88E5"),
}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NeuroScanAI")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=f"{APP_TITLE} — Clinical MRI Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS — CLINICAL DARK THEME
# ─────────────────────────────────────────────────────────────────────────────

CLINICAL_CSS = """
<style>
  /* ── Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Syne:wght@700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
  }

  /* ── Base ── */
  .main { background: #0a0e1a; }
  .block-container { padding: 1.5rem 2rem 3rem; max-width: 1400px; }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0a1520 100%);
    border-right: 1px solid #1a2840;
  }
  section[data-testid="stSidebar"] * { color: #c8d8e8 !important; }

  /* ── Header Banner ── */
  .neuroscan-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #0a1e35 40%, #061525 100%);
    border: 1px solid #1a3050;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
    box-shadow: 0 4px 30px rgba(0,120,255,0.08);
  }
  .neuroscan-logo { font-size: 3rem; }
  .neuroscan-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #e8f4ff;
    margin: 0;
    letter-spacing: -0.5px;
  }
  .neuroscan-subtitle {
    color: #5b8db8;
    font-size: 0.85rem;
    font-weight: 500;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.2rem;
  }
  .neuroscan-badge {
    margin-left: auto;
    background: #0a2540;
    border: 1px solid #1a4070;
    border-radius: 6px;
    padding: 0.5rem 1rem;
    text-align: right;
  }
  .neuroscan-badge span { color: #4a9eff; font-size: 0.78rem; font-family: 'IBM Plex Mono'; }

  /* ── Cards ── */
  .clinical-card {
    background: #0d1b2a;
    border: 1px solid #1a2840;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
  }
  .clinical-card h3 {
    color: #5b8db8;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
  }
  .metric-large {
    font-family: 'Syne', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: #e8f4ff;
  }

  /* ── Diagnosis Panel ── */
  .diagnosis-positive {
    background: linear-gradient(135deg, #1a0a0a, #200d0d);
    border: 2px solid #7a1a1a;
    border-left: 5px solid #E53935;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
  }
  .diagnosis-negative {
    background: linear-gradient(135deg, #0a1a0a, #0d200d);
    border: 2px solid #1a5c1a;
    border-left: 5px solid #43A047;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
  }
  .diagnosis-label {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    margin: 0;
  }
  .diagnosis-conf {
    font-size: 0.9rem;
    color: #8ab0cc;
    margin-top: 0.25rem;
  }
  .risk-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    margin-top: 0.5rem;
  }

  /* ── Upload Zone ── */
  .upload-zone {
    background: #0d1b2a;
    border: 2px dashed #1a3050;
    border-radius: 12px;
    padding: 2.5rem;
    text-align: center;
    transition: border-color 0.3s;
  }
  .upload-zone:hover { border-color: #2a5080; }
  .upload-icon { font-size: 3rem; margin-bottom: 0.5rem; }
  .upload-text { color: #5b8db8; font-size: 0.9rem; }

  /* ── Progress Steps ── */
  .step-item {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.5rem 0;
    color: #8ab0cc;
    font-size: 0.85rem;
  }
  .step-icon { font-size: 1.1rem; }

  /* ── Tables ── */
  .prob-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
  }
  .prob-table th {
    color: #5b8db8;
    text-transform: uppercase;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    padding: 0.5rem;
    border-bottom: 1px solid #1a2840;
  }
  .prob-table td {
    color: #c8d8e8;
    padding: 0.5rem;
    border-bottom: 1px solid #111c28;
  }

  /* ── Section Headers ── */
  .section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #e8f4ff;
    border-bottom: 2px solid #1a3050;
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
    margin-top: 1.5rem;
  }

  /* ── Warning / Info Boxes ── */
  .disclaimer-box {
    background: #0a1520;
    border: 1px solid #2a4060;
    border-left: 4px solid #4a7aaa;
    border-radius: 6px;
    padding: 0.85rem 1rem;
    font-size: 0.78rem;
    color: #7090aa;
    margin-top: 1rem;
  }

  /* ── Confidence Bar ── */
  .conf-bar-outer {
    background: #0a1520;
    border-radius: 4px;
    height: 8px;
    overflow: hidden;
    margin-top: 0.25rem;
  }
  .conf-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.6s ease;
  }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0a0e1a; }
  ::-webkit-scrollbar-thumb { background: #1a3050; border-radius: 3px; }

  /* ── Hide Streamlit defaults ── */
  #MainMenu, footer { visibility: hidden; }
  .stDeployButton { display: none; }
  h1, h2, h3 { color: #e8f4ff !important; }
  p, li { color: #b0c8dc; }
  .stTabs [data-baseweb="tab"] {
    color: #5b8db8;
    background: transparent;
    border-bottom: 2px solid transparent;
    padding: 0.5rem 1rem;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.05em;
  }
  .stTabs [aria-selected="true"] {
    color: #4a9eff !important;
    border-bottom-color: #4a9eff !important;
    background: transparent !important;
  }
  .stButton>button {
    background: linear-gradient(135deg, #0d4a8a, #0a3a6a);
    color: #e8f4ff;
    border: 1px solid #1a5aaa;
    border-radius: 6px;
    font-weight: 600;
    letter-spacing: 0.05em;
    transition: all 0.2s;
  }
  .stButton>button:hover {
    background: linear-gradient(135deg, #1a5aaa, #0d4a8a);
    border-color: #2a7acc;
    transform: translateY(-1px);
  }
</style>
"""

st.markdown(CLINICAL_CSS, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "model":           None,
        "model_loaded":    False,
        "model_error":     None,
        "uploaded_image":  None,
        "original_pil":    None,
        "processed_arr":   None,
        "results":         None,
        "gradcam_fig":     None,
        "seg_fig":         None,
        "analytics":       None,
        "pdf_bytes":       None,
        "analysis_done":   False,
        "active_tab":      0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model(path: str):
    """Load the saved NeuroScan model with full error handling."""
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is not available.")

    candidates = [path, FALLBACK_MODEL_PATH]
    for candidate in candidates:
        if os.path.exists(candidate):
            try:
                mdl = tf.keras.models.load_model(candidate)
                logger.info(f"Model loaded from: {candidate}")
                # Verify target Grad-CAM layer
                layer_names = [l.name for l in mdl.layers]
                if GRADCAM_LAYER not in layer_names:
                    logger.warning(f"Grad-CAM layer '{GRADCAM_LAYER}' not found. "
                                   f"Will use last Conv layer.")
                return mdl
            except Exception as e:
                logger.error(f"Failed to load {candidate}: {e}")
                continue
    raise FileNotFoundError(
        f"No model file found. Expected: {path} or {FALLBACK_MODEL_PATH}. "
        "Please upload your model file or set NEUROSCAN_MODEL_PATH."
    )


def get_model():
    """Return cached model or attempt lazy load."""
    if st.session_state["model"] is not None:
        return st.session_state["model"]
    try:
        mdl = load_model(MODEL_PATH)
        st.session_state["model"] = mdl
        st.session_state["model_loaded"] = True
        return mdl
    except Exception as e:
        st.session_state["model_error"] = str(e)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def crop_brain_contour(image: np.ndarray, target_size=IMG_SIZE) -> np.ndarray:
    """
    Extract brain ROI using Otsu thresholding + contour bounding box.
    Returns float32 array in [0, 255] — compatible with EfficientNetB0's
    built-in preprocessing (include_preprocessing=True).
    """
    if image is None or image.size == 0:
        return np.zeros((*target_size, 3), dtype=np.float32)

    # Ensure BGR
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w > 20 and h > 20:
            image = image[y:y + h, x:x + w]

    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)
    return img_resized.astype(np.float32)


def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL image to BGR numpy array."""
    arr = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


# ─────────────────────────────────────────────────────────────────────────────
# GRAD-CAM
# ─────────────────────────────────────────────────────────────────────────────

def get_gradcam_layer(model) -> str:
    """Find the best available Grad-CAM layer."""
    layer_names = [l.name for l in model.layers]
    if GRADCAM_LAYER in layer_names:
        return GRADCAM_LAYER
    # Fallback: last Conv2D or activation layer
    for layer in reversed(model.layers):
        if isinstance(layer, (
            tf.keras.layers.Conv2D,
            tf.keras.layers.Activation,
            tf.keras.layers.BatchNormalization,
        )):
            return layer.name
    return model.layers[-3].name


def generate_gradcam(img_array: np.ndarray, model, pred_class_idx: int = None):
    """
    Full Grad-CAM implementation.

    Parameters
    ----------
    img_array : float32 (1, 224, 224, 3) in [0, 255]
    model     : loaded Keras model
    pred_class_idx : override predicted class (or None for argmax)

    Returns
    -------
    heatmap       : float32 (H, W) in [0, 1]
    pred_class    : int
    pred_probs    : ndarray (4,)
    """
    layer_name = get_gradcam_layer(model)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    img_tensor = tf.cast(img_array, tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_output, predictions = grad_model(img_tensor, training=False)
        if pred_class_idx is None:
            pred_class_idx = int(tf.argmax(predictions[0]).numpy())
        class_score = predictions[:, pred_class_idx]

    grads = tape.gradient(class_score, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out_0 = conv_output[0]
    heatmap = tf.reduce_sum(conv_out_0 * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(heatmap)

    hm_max = tf.reduce_max(heatmap)
    if hm_max > 1e-8:
        heatmap = heatmap / hm_max
    else:
        heatmap = tf.zeros_like(heatmap)

    return (
        heatmap.numpy().astype(np.float32),
        pred_class_idx,
        predictions[0].numpy()
    )


def overlay_gradcam(original_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.40):
    """Overlay Grad-CAM heatmap onto original RGB image."""
    if original_rgb.dtype == np.float32:
        orig = np.clip(original_rgb, 0, 255).astype(np.uint8)
    else:
        orig = original_rgb.copy()

    h_resized = cv2.resize(heatmap, (orig.shape[1], orig.shape[0]))
    hm_u8 = np.uint8(255 * h_resized)
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig, 1 - alpha, hm_rgb, alpha, 0)
    return overlay


# ─────────────────────────────────────────────────────────────────────────────
# MONTE CARLO DROPOUT UNCERTAINTY
# ─────────────────────────────────────────────────────────────────────────────

def mc_predict(model, img_array: np.ndarray, n_samples: int = MC_SAMPLES):
    """
    Monte Carlo Dropout inference for uncertainty quantification.

    Returns
    -------
    mean_probs : ndarray (4,)
    std_probs  : ndarray (4,)
    confidence : float  — confidence in winning class
    uncertainty: float  — mean std across classes
    """
    preds = np.stack([
        model(img_array, training=True).numpy()[0]
        for _ in range(n_samples)
    ], axis=0)

    mean_probs = preds.mean(axis=0)
    std_probs  = preds.std(axis=0)
    pred_class = int(np.argmax(mean_probs))
    confidence = float(mean_probs[pred_class])
    uncertainty = float(std_probs.mean())

    return mean_probs, std_probs, confidence, uncertainty, pred_class


# ─────────────────────────────────────────────────────────────────────────────
# TEST-TIME AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def tta_predict(model, img_array: np.ndarray, n_steps: int = TTA_STEPS):
    """
    Test-Time Augmentation ensemble prediction.
    Applies flips and small rotations to reduce prediction variance.
    """
    base_img = img_array[0]  # (224, 224, 3)
    aug_preds = []

    for _ in range(n_steps):
        aug = base_img.copy()

        # Horizontal flip (50%)
        if np.random.rand() > 0.5:
            aug = np.fliplr(aug)

        # Rotation ±15°
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-15, 15)
            cx, cy = IMG_SIZE[1] // 2, IMG_SIZE[0] // 2
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            aug = cv2.warpAffine(aug, M, IMG_SIZE,
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)

        # Brightness variation ±10%
        aug = np.clip(aug * np.random.uniform(0.90, 1.10), 0, 255)

        batch = np.expand_dims(aug, 0).astype(np.float32)
        pred  = model.predict(batch, verbose=0)[0]
        aug_preds.append(pred)

    stacked = np.stack(aug_preds, axis=0)
    mean_pred = stacked.mean(axis=0)
    return mean_pred


# ─────────────────────────────────────────────────────────────────────────────
# SEGMENTATION (Clinically-annotated morphological approach)
# ─────────────────────────────────────────────────────────────────────────────

def segment_tumor_morphological(img_rgb: np.ndarray):
    """
    Morphological tumor segmentation on MRI images.

    Uses adaptive thresholding + connected components to isolate
    high-intensity lesion regions consistent with tumor tissue.

    NOTE: This is a signal-processing approximation. A trained
    segmentation model (e.g. Attention U-Net on BRATS) would provide
    superior accuracy. This approach is provided for cases where
    the segmentation model weights are unavailable.

    Returns
    -------
    mask        : uint8 (H, W) binary mask
    contours    : list of contour points
    analytics   : dict with area, centroid, bounding box, etc.
    """
    if img_rgb.dtype == np.float32:
        img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # CLAHE enhancement for lesion contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Adaptive threshold to capture hypointense/hyperintense regions
    thresh = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 21, 5
    )

    # Morphological close to fill holes in lesion mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )

    # Select significant components (not background)
    min_area = int(img_rgb.shape[0] * img_rgb.shape[1] * 0.005)   # ≥ 0.5% of image
    max_area = int(img_rgb.shape[0] * img_rgb.shape[1] * 0.60)    # ≤ 60% of image

    tumor_mask = np.zeros_like(opened)
    regions = []

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            component_mask = (labels == label).astype(np.uint8) * 255
            tumor_mask = cv2.bitwise_or(tumor_mask, component_mask)
            regions.append({
                "area_px":  area,
                "centroid": (float(centroids[label][0]), float(centroids[label][1])),
                "bbox":     (
                    int(stats[label, cv2.CC_STAT_LEFT]),
                    int(stats[label, cv2.CC_STAT_TOP]),
                    int(stats[label, cv2.CC_STAT_WIDTH]),
                    int(stats[label, cv2.CC_STAT_HEIGHT])
                ),
            })

    # Extract final contours
    contours, _ = cv2.findContours(
        tumor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # ── Compute analytics ──────────────────────────────────────────────────
    total_pixels = img_rgb.shape[0] * img_rgb.shape[1]
    tumor_pixels = int(tumor_mask.sum() / 255)
    tumor_area_pct = (tumor_pixels / total_pixels) * 100

    # Pixel spacing assumption: 1 mm²/pixel at 224×224 for 22.4×22.4 cm FOV
    # Standard brain MRI FOV ≈ 220–250 mm → pixel size ≈ 1 mm
    pixel_spacing_mm = 220 / 224
    tumor_area_mm2 = tumor_pixels * (pixel_spacing_mm ** 2)

    # Dominant region
    dominant = None
    if regions:
        dominant = max(regions, key=lambda r: r["area_px"])

    # Location estimation
    location = "Not Detected"
    laterality = "N/A"
    if dominant:
        cx, cy = dominant["centroid"]
        W, H = img_rgb.shape[1], img_rgb.shape[0]
        lateral = "Left" if cx < W / 2 else "Right"
        vertical = "Superior" if cy < H / 3 else ("Inferior" if cy > 2 * H / 3 else "Central")
        location = f"{vertical} Region"
        laterality = lateral

    analytics = {
        "tumor_pixels":      tumor_pixels,
        "total_pixels":      total_pixels,
        "tumor_area_pct":    round(tumor_area_pct, 2),
        "tumor_area_mm2":    round(tumor_area_mm2, 1),
        "num_regions":       len(regions),
        "location":          location,
        "laterality":        laterality,
        "dominant_region":   dominant,
        "pixel_spacing_mm":  round(pixel_spacing_mm, 3),
    }

    return tumor_mask, contours, analytics


def render_segmentation_figure(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    contours,
    analytics: dict,
    class_label: str
) -> plt.Figure:
    """Render a publication-quality segmentation visualization."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#0a0e1a")

    for ax in axes:
        ax.set_facecolor("#0d1b2a")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1a2840")

    # ── Panel 1: Original ──────────────────────────────────────────────────
    orig = np.clip(img_rgb, 0, 255).astype(np.uint8) if img_rgb.dtype == np.float32 else img_rgb
    axes[0].imshow(orig, cmap="gray" if orig.ndim == 2 else None)
    axes[0].set_title("Original MRI", color="#c8d8e8", fontsize=11, pad=8)
    axes[0].axis("off")

    # ── Panel 2: Segmentation Overlay ─────────────────────────────────────
    overlay = orig.copy()
    if mask.any() and contours:
        # Red-tinted tumor region
        tumor_region = (mask > 0)
        overlay[tumor_region] = (
            overlay[tumor_region] * 0.4
            + np.array([220, 50, 50]) * 0.6
        ).astype(np.uint8)
        cv2.drawContours(overlay, contours, -1, (255, 80, 80), 2)

    axes[1].imshow(overlay)
    axes[1].set_title("Lesion Segmentation", color="#c8d8e8", fontsize=11, pad=8)
    axes[1].axis("off")

    # ── Panel 3: Binary Mask ───────────────────────────────────────────────
    cmap = LinearSegmentedColormap.from_list("tumor", ["#0a0e1a", "#E53935"])
    axes[2].imshow(mask, cmap=cmap, vmin=0, vmax=255)
    axes[2].set_title("Tumor Probability Map", color="#c8d8e8", fontsize=11, pad=8)
    axes[2].axis("off")

    # ── Footer analytics ──────────────────────────────────────────────────
    info = (
        f"Area: {analytics['tumor_area_pct']:.1f}% of slice  |  "
        f"≈ {analytics['tumor_area_mm2']:.0f} mm²  |  "
        f"Location: {analytics['laterality']} {analytics['location']}  |  "
        f"Regions: {analytics['num_regions']}"
    )
    fig.text(0.5, 0.02, info, ha="center", color="#5b8db8", fontsize=9)

    fig.suptitle(
        f"Lesion Analysis — Predicted: {class_label}",
        color="#e8f4ff", fontsize=13, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# FULL INFERENCE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_full_inference(model, pil_image: Image.Image) -> dict:
    """
    Execute the complete NeuroScan inference pipeline.

    1. Preprocessing
    2. Standard prediction
    3. Monte Carlo Dropout uncertainty
    4. Test-Time Augmentation
    5. Ensemble voting
    6. Grad-CAM generation
    7. Segmentation
    8. Analytics compilation
    """
    # ── Preprocess ────────────────────────────────────────────────────────
    cv2_img = pil_to_cv2(pil_image)
    processed = crop_brain_contour(cv2_img)
    img_batch = np.expand_dims(processed, axis=0).astype(np.float32)

    # ── Standard Prediction ───────────────────────────────────────────────
    std_probs = model.predict(img_batch, verbose=0)[0]
    std_class = int(np.argmax(std_probs))

    # ── MC Dropout ────────────────────────────────────────────────────────
    mc_mean, mc_std, mc_conf, mc_uncertainty, mc_class = mc_predict(model, img_batch)

    # ── TTA ───────────────────────────────────────────────────────────────
    tta_probs = tta_predict(model, img_batch)
    tta_class = int(np.argmax(tta_probs))

    # ── Ensemble (weighted mean) ───────────────────────────────────────────
    # Standard (0.5) + MC Dropout (0.3) + TTA (0.2)
    ensemble_probs = (
        0.50 * std_probs
        + 0.30 * mc_mean
        + 0.20 * tta_probs
    )
    ensemble_class = int(np.argmax(ensemble_probs))
    ensemble_conf  = float(ensemble_probs[ensemble_class])

    final_label = CLASS_NAMES[ensemble_class]
    final_raw   = CLASS_NAMES_RAW[ensemble_class]

    # ── Grad-CAM ──────────────────────────────────────────────────────────
    try:
        heatmap, _, _ = generate_gradcam(img_batch, model, ensemble_class)
        # Overlay on processed image
        orig_uint8 = np.clip(processed, 0, 255).astype(np.uint8)
        gradcam_overlay = overlay_gradcam(orig_uint8, heatmap)
    except Exception as e:
        logger.warning(f"Grad-CAM failed: {e}")
        heatmap = np.zeros(IMG_SIZE, dtype=np.float32)
        gradcam_overlay = np.clip(processed, 0, 255).astype(np.uint8)

    # ── Segmentation ──────────────────────────────────────────────────────
    mask, contours, analytics = segment_tumor_morphological(
        np.clip(processed, 0, 255).astype(np.uint8)
    )

    # ── Risk Level ────────────────────────────────────────────────────────
    risk_level, risk_color = RISK_MAP[final_label]

    # ── Compile results ───────────────────────────────────────────────────
    results = {
        "timestamp":       datetime.datetime.now().isoformat(),
        "prediction": {
            "class_id":    ensemble_class,
            "label":       final_label,
            "label_raw":   final_raw,
            "confidence":  ensemble_conf,
            "risk_level":  risk_level,
            "risk_color":  risk_color,
        },
        "probabilities": {
            "standard":    std_probs.tolist(),
            "mc_dropout":  mc_mean.tolist(),
            "tta":         tta_probs.tolist(),
            "ensemble":    ensemble_probs.tolist(),
        },
        "uncertainty": {
            "mean_std":    float(mc_std.mean()),
            "per_class":   mc_std.tolist(),
            "uncertainty_level": (
                "Low" if mc_uncertainty < 0.05
                else "Moderate" if mc_uncertainty < 0.12
                else "High"
            ),
        },
        "consensus": {
            "standard":    CLASS_NAMES[std_class],
            "mc_dropout":  CLASS_NAMES[mc_class],
            "tta":         CLASS_NAMES[tta_class],
            "agreement":   sum([
                std_class == ensemble_class,
                mc_class  == ensemble_class,
                tta_class == ensemble_class,
            ]) / 3.0,
        },
        "segmentation":    analytics,
        "arrays": {
            "processed":       processed,
            "heatmap":         heatmap,
            "gradcam_overlay": gradcam_overlay,
            "mask":            mask,
            "contours":        contours,
        }
    }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# PDF REPORT GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_clinical_pdf(results: dict, original_pil: Image.Image) -> bytes:
    """
    Generate a hospital-grade AI-assisted clinical report as PDF bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
    )

    # ── Styles ─────────────────────────────────────────────────────────────
    base_styles = getSampleStyleSheet()

    DARK_NAVY    = colors.HexColor("#0d1b2a")
    MED_BLUE     = colors.HexColor("#1a3050")
    ACCENT_BLUE  = colors.HexColor("#4a7aaa")
    LIGHT_BLUE   = colors.HexColor("#c8d8e8")
    RED          = colors.HexColor("#E53935")
    GREEN        = colors.HexColor("#43A047")
    ORANGE       = colors.HexColor("#FB8C00")
    WHITE        = colors.HexColor("#ffffff")
    LIGHT_GREY   = colors.HexColor("#f5f7fa")
    MID_GREY     = colors.HexColor("#e0e8f0")
    BODY_TEXT    = colors.HexColor("#2a3a4a")

    title_style = ParagraphStyle(
        "ClinTitle", parent=base_styles["Title"],
        fontName="Helvetica-Bold", fontSize=18,
        textColor=DARK_NAVY, alignment=TA_CENTER, spaceAfter=4,
        spaceBefore=0,
    )
    subtitle_style = ParagraphStyle(
        "ClinSubtitle", parent=base_styles["Normal"],
        fontName="Helvetica", fontSize=10,
        textColor=ACCENT_BLUE, alignment=TA_CENTER, spaceAfter=2,
    )
    h1_style = ParagraphStyle(
        "ClinH1", parent=base_styles["Heading1"],
        fontName="Helvetica-Bold", fontSize=12,
        textColor=DARK_NAVY, spaceBefore=12, spaceAfter=4,
    )
    h2_style = ParagraphStyle(
        "ClinH2", parent=base_styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=10,
        textColor=ACCENT_BLUE, spaceBefore=8, spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "ClinBody", parent=base_styles["Normal"],
        fontName="Helvetica", fontSize=9,
        textColor=BODY_TEXT, leading=14, spaceAfter=4,
        alignment=TA_JUSTIFY,
    )
    disclaimer_style = ParagraphStyle(
        "ClinDisclaimer", parent=base_styles["Normal"],
        fontName="Helvetica-Oblique", fontSize=8,
        textColor=ACCENT_BLUE, leading=12, alignment=TA_JUSTIFY,
    )

    elements = []

    pred   = results["prediction"]
    probs  = results["probabilities"]
    unc    = results["uncertainty"]
    cons   = results["consensus"]
    seg    = results["segmentation"]
    ts_str = datetime.datetime.fromisoformat(results["timestamp"]).strftime(
        "%d %B %Y — %H:%M:%S"
    )
    report_id = "NS-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    risk_color = (
        RED    if pred["risk_level"] == "HIGH"
        else ORANGE if pred["risk_level"] == "MEDIUM"
        else GREEN
    )

    # ── Header ─────────────────────────────────────────────────────────────
    header_table = Table(
        [[
            Paragraph("🧠", ParagraphStyle("icon", fontSize=28, alignment=TA_CENTER)),
            Table([[
                Paragraph("NeuroScan AI — Clinical Imaging Report", title_style),
                Paragraph("Artificial Intelligence — Assisted Neuro-Radiological Analysis", subtitle_style),
            ]], colWidths=["100%"]),
        ]],
        colWidths=[1.2 * cm, None]
    )
    header_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(header_table)
    elements.append(HRFlowable(width="100%", thickness=2, color=MED_BLUE, spaceAfter=8))

    # ── Report meta ────────────────────────────────────────────────────────
    meta_data = [
        ["Report ID",       report_id,          "Generated",   ts_str],
        ["System Version",  "NeuroScan AI v2.0", "Status",      "AI-Assisted Screening"],
        ["Model",           "EfficientNetB0",    "Pipeline",    "Standard + MC Dropout + TTA"],
    ]
    meta_table = Table(meta_data, colWidths=[2.5 * cm, 6.5 * cm, 2.5 * cm, 5.5 * cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME",    (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 0), (-1, -1), 8),
        ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",    (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",   (0, 0), (-1, -1), BODY_TEXT),
        ("TEXTCOLOR",   (0, 0), (0, -1), ACCENT_BLUE),
        ("TEXTCOLOR",   (2, 0), (2, -1), ACCENT_BLUE),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [LIGHT_GREY, WHITE]),
        ("GRID",        (0, 0), (-1, -1), 0.5, MID_GREY),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 12))

    # ── Primary Diagnosis ──────────────────────────────────────────────────
    elements.append(Paragraph("PRIMARY AI DIAGNOSIS", h1_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=MED_BLUE, spaceAfter=6))

    diag_label = pred["label"].upper()
    conf_pct   = pred["confidence"] * 100
    risk       = pred["risk_level"]

    diag_data = [
        [
            Paragraph(f"<b>AI Impression:</b>", ParagraphStyle("dh", fontName="Helvetica-Bold", fontSize=9, textColor=ACCENT_BLUE)),
            Paragraph(f"<b>{diag_label}</b>", ParagraphStyle("dv", fontName="Helvetica-Bold", fontSize=14, textColor=DARK_NAVY)),
        ],
        [
            Paragraph("<b>Ensemble Confidence:</b>", ParagraphStyle("dh", fontName="Helvetica-Bold", fontSize=9, textColor=ACCENT_BLUE)),
            Paragraph(f"{conf_pct:.2f}%", ParagraphStyle("dv", fontName="Helvetica-Bold", fontSize=12, textColor=DARK_NAVY)),
        ],
        [
            Paragraph("<b>Clinical Risk Level:</b>", ParagraphStyle("dh", fontName="Helvetica-Bold", fontSize=9, textColor=ACCENT_BLUE)),
            Paragraph(f"<b>{risk}</b>", ParagraphStyle("dv", fontName="Helvetica-Bold", fontSize=12, textColor=risk_color)),
        ],
        [
            Paragraph("<b>Uncertainty Level:</b>", ParagraphStyle("dh", fontName="Helvetica-Bold", fontSize=9, textColor=ACCENT_BLUE)),
            Paragraph(unc["uncertainty_level"], ParagraphStyle("dv", fontName="Helvetica", fontSize=10, textColor=BODY_TEXT)),
        ],
    ]
    diag_table = Table(diag_data, colWidths=[4 * cm, 13 * cm])
    diag_table.setStyle(TableStyle([
        ("VALIGN",   (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [LIGHT_GREY, WHITE]),
        ("GRID",     (0, 0), (-1, -1), 0.5, MID_GREY),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
    ]))
    elements.append(diag_table)
    elements.append(Spacer(1, 10))

    # ── Class Probabilities ────────────────────────────────────────────────
    elements.append(Paragraph("CLASSIFICATION PROBABILITIES", h1_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=MED_BLUE, spaceAfter=6))

    ens_probs = probs["ensemble"]
    prob_header = [
        Paragraph("<b>Tumor Class</b>", ParagraphStyle("ph", fontName="Helvetica-Bold", fontSize=9, textColor=WHITE)),
        Paragraph("<b>Ensemble</b>", ParagraphStyle("ph", fontName="Helvetica-Bold", fontSize=9, textColor=WHITE, alignment=TA_CENTER)),
        Paragraph("<b>Standard</b>", ParagraphStyle("ph", fontName="Helvetica-Bold", fontSize=9, textColor=WHITE, alignment=TA_CENTER)),
        Paragraph("<b>MC Dropout</b>", ParagraphStyle("ph", fontName="Helvetica-Bold", fontSize=9, textColor=WHITE, alignment=TA_CENTER)),
        Paragraph("<b>TTA</b>", ParagraphStyle("ph", fontName="Helvetica-Bold", fontSize=9, textColor=WHITE, alignment=TA_CENTER)),
        Paragraph("<b>Status</b>", ParagraphStyle("ph", fontName="Helvetica-Bold", fontSize=9, textColor=WHITE, alignment=TA_CENTER)),
    ]
    prob_rows = [prob_header]
    for i, cls_name in enumerate(CLASS_NAMES):
        is_pred = (i == pred["class_id"])
        row_color = LIGHT_GREY if i % 2 == 0 else WHITE
        status = "✓ DETECTED" if is_pred else "—"
        prob_rows.append([
            Paragraph(cls_name, ParagraphStyle("pc", fontName="Helvetica-Bold" if is_pred else "Helvetica", fontSize=9, textColor=DARK_NAVY)),
            Paragraph(f"{ens_probs[i]*100:.2f}%", ParagraphStyle("pv", fontSize=9, alignment=TA_CENTER, textColor=DARK_NAVY, fontName="Helvetica-Bold" if is_pred else "Helvetica")),
            Paragraph(f"{probs['standard'][i]*100:.2f}%", ParagraphStyle("pv2", fontSize=9, alignment=TA_CENTER, textColor=BODY_TEXT)),
            Paragraph(f"{probs['mc_dropout'][i]*100:.2f}%", ParagraphStyle("pv3", fontSize=9, alignment=TA_CENTER, textColor=BODY_TEXT)),
            Paragraph(f"{probs['tta'][i]*100:.2f}%", ParagraphStyle("pv4", fontSize=9, alignment=TA_CENTER, textColor=BODY_TEXT)),
            Paragraph(status, ParagraphStyle("ps", fontSize=9, alignment=TA_CENTER, textColor=GREEN if is_pred else BODY_TEXT, fontName="Helvetica-Bold" if is_pred else "Helvetica")),
        ])

    prob_table = Table(prob_rows, colWidths=[3.5 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm, 2.5 * cm])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), MED_BLUE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GREY, WHITE]),
        ("GRID",        (0, 0), (-1, -1), 0.5, MID_GREY),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
    ]))
    elements.append(prob_table)
    elements.append(Spacer(1, 10))

    # ── Ensemble Consensus ────────────────────────────────────────────────
    elements.append(Paragraph("ENSEMBLE CONSENSUS & UNCERTAINTY", h1_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=MED_BLUE, spaceAfter=6))

    cons_data = [
        ["Pipeline",         "Prediction",           "Agreement"],
        ["Standard Forward", cons["standard"],        "—"],
        ["MC Dropout",       cons["mc_dropout"],      "—"],
        ["TTA Ensemble",     cons["tta"],              "—"],
        ["Final Ensemble",   pred["label"],           f"{cons['agreement']*100:.0f}%"],
    ]
    cons_table = Table(cons_data, colWidths=[5 * cm, 5 * cm, 7 * cm])
    cons_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT_BLUE),
        ("TEXTCOLOR",  (0, 0), (-1, 0), WHITE),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GREY, WHITE]),
        ("GRID",       (0, 0), (-1, -1), 0.5, MID_GREY),
        ("FONTSIZE",   (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("FONTNAME",   (0, -1), (-1, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",  (0, 0), (-1, -1), BODY_TEXT),
        ("TEXTCOLOR",  (0, 0), (-1, 0), WHITE),
    ]))
    elements.append(cons_table)
    elements.append(Spacer(1, 8))

    uncertainty_text = (
        f"Predictive uncertainty (mean σ across MC Dropout samples): "
        f"{unc['mean_std']:.4f} — classified as <b>{unc['uncertainty_level']}</b> uncertainty. "
        f"Per-class σ values: "
        + ", ".join([f"{CLASS_NAMES[i]}: {v:.4f}" for i, v in enumerate(unc['per_class'])])
    )
    elements.append(Paragraph(uncertainty_text, body_style))
    elements.append(Spacer(1, 10))

    # ── Lesion Analytics ──────────────────────────────────────────────────
    if seg["tumor_pixels"] > 0:
        elements.append(Paragraph("LESION MORPHOMETRIC ANALYSIS", h1_style))
        elements.append(HRFlowable(width="100%", thickness=1, color=MED_BLUE, spaceAfter=6))

        seg_data = [
            ["Parameter",             "Value",                     "Unit"],
            ["Estimated Lesion Area", f"{seg['tumor_area_pct']:.2f}%", "% of visible slice"],
            ["Approximate Area",      f"{seg['tumor_area_mm2']:.0f}", "mm²"],
            ["Lesion Regions",        str(seg["num_regions"]),      "count"],
            ["Estimated Location",    seg["location"],              "anatomical region"],
            ["Laterality",            seg["laterality"],            "hemisphere"],
        ]
        seg_table = Table(seg_data, colWidths=[6 * cm, 6 * cm, 5 * cm])
        seg_table.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), MED_BLUE),
            ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GREY, WHITE]),
            ("GRID",        (0, 0), (-1, -1), 0.5, MID_GREY),
            ("FONTSIZE",    (0, 0), (-1, -1), 9),
            ("TOPPADDING",  (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("TEXTCOLOR",   (0, 0), (-1, -1), BODY_TEXT),
            ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
        ]))
        elements.append(seg_table)
        elements.append(Spacer(1, 6))

        elements.append(Paragraph(
            "<b>NOTE:</b> Morphometric values are estimated via adaptive morphological segmentation "
            "on the preprocessed 224×224 image. Values are approximations assuming a "
            f"standard brain MRI FOV of 220 mm (pixel spacing: "
            f"≈ {seg['pixel_spacing_mm']:.2f} mm/pixel). "
            "These measurements are NOT intended for direct clinical use without radiologist review.",
            disclaimer_style
        ))
        elements.append(Spacer(1, 10))

    # ── Clinical Interpretation ────────────────────────────────────────────
    elements.append(Paragraph("CLINICAL INTERPRETATION", h1_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=MED_BLUE, spaceAfter=6))

    interpretations = {
        "Glioma": (
            "The AI system has identified imaging features consistent with glioma, "
            "a category of primary brain tumors arising from glial cells. Gliomas range "
            "from low-grade (WHO Grade I–II) to high-grade (WHO Grade III–IV, including "
            "Glioblastoma Multiforme). MRI characteristics such as irregular enhancement "
            "pattern, mass effect, and surrounding edema are relevant to grading. "
            "Urgent neuro-oncology referral and consideration of stereotactic biopsy or "
            "surgical resection planning is recommended."
        ),
        "Meningioma": (
            "Imaging features are consistent with meningioma, a typically slow-growing "
            "extra-axial tumor arising from the meninges. Most meningiomas are benign "
            "(WHO Grade I), though atypical (Grade II) and anaplastic (Grade III) variants "
            "exist. Characteristic features include a dural tail sign, homogeneous enhancement, "
            "and well-defined margins. Neurosurgical consultation for risk-benefit assessment "
            "of surgical resection versus watchful waiting is recommended."
        ),
        "No Tumor": (
            "No imaging features consistent with intracranial neoplasm were identified "
            "by the AI analysis. The MRI sequence appears within normal limits for the "
            "evaluated parameters. Routine clinical follow-up is advised per the referring "
            "clinician's protocol. Clinical symptoms should continue to guide management "
            "decisions regardless of this AI result."
        ),
        "Pituitary": (
            "Imaging features are consistent with a pituitary region lesion. Pituitary "
            "adenomas are the most common sellar/suprasellar mass and are classified as "
            "microadenomas (<10 mm) or macroadenomas (≥10 mm). Endocrinological evaluation "
            "for hormonal hypersecretion syndromes (acromegaly, Cushing's disease, "
            "hyperprolactinaemia) and visual field assessment for optic chiasm compression "
            "are recommended. Neurosurgical or neuro-endocrinology referral is indicated."
        ),
    }

    interpretation_text = interpretations.get(pred["label"], "Interpretation not available.")
    elements.append(Paragraph(interpretation_text, body_style))
    elements.append(Spacer(1, 6))

    # Recommendation
    recs = {
        "Glioma":     "Urgent neuro-oncology referral. Consider MR spectroscopy, perfusion imaging, and tissue sampling.",
        "Meningioma": "Neurosurgical consultation. Consider contrast-enhanced MRI and visual field assessment.",
        "No Tumor":   "Routine monitoring. Correlate with clinical presentation and symptoms.",
        "Pituitary":  "Endocrinology and neurosurgery referral. Pituitary hormone panel and visual field testing.",
    }
    rec_text = recs.get(pred["label"], "Clinical correlation recommended.")
    elements.append(Paragraph(f"<b>Recommendation:</b> {rec_text}", body_style))
    elements.append(Spacer(1, 10))

    # ── Technical Appendix ────────────────────────────────────────────────
    elements.append(Paragraph("TECHNICAL INFORMATION", h1_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=MED_BLUE, spaceAfter=6))

    tech_data = [
        ["Component",          "Detail"],
        ["Model Architecture",  "EfficientNetB0 + GAP + Dropout(0.40) + Dense(128) + Softmax"],
        ["Training Dataset",    "Brain Tumor MRI Dataset (Masoud Nickparvar) — 7,023 images"],
        ["Classes",             "Glioma | Meningioma | No Tumor | Pituitary"],
        ["Validation Accuracy", "96.96% (validation set)"],
        ["Test Accuracy",       "97.81% (sealed test set)"],
        ["XAI Method",          f"Grad-CAM (layer: {GRADCAM_LAYER})"],
        ["Uncertainty",         f"Monte Carlo Dropout (n={MC_SAMPLES} samples)"],
        ["Robustness",          f"Test-Time Augmentation (n={TTA_STEPS} augmentations)"],
        ["Preprocessing",       "Brain ROI crop (Otsu) → Resize 224×224 → EfficientNetB0 built-in normalisation"],
    ]
    tech_table = Table(tech_data, colWidths=[5 * cm, 12 * cm])
    tech_table.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), DARK_NAVY),
        ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GREY, WHITE]),
        ("GRID",        (0, 0), (-1, -1), 0.5, MID_GREY),
        ("FONTSIZE",    (0, 0), (-1, -1), 8),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR",   (0, 0), (-1, -1), BODY_TEXT),
        ("TEXTCOLOR",   (0, 0), (-1, 0), WHITE),
    ]))
    elements.append(tech_table)
    elements.append(Spacer(1, 16))

    # ── Disclaimer ────────────────────────────────────────────────────────
    elements.append(HRFlowable(width="100%", thickness=2, color=MED_BLUE, spaceAfter=8))
    elements.append(Paragraph("IMPORTANT CLINICAL DISCLAIMER", h2_style))
    elements.append(Paragraph(
        "NeuroScan AI is an experimental artificial intelligence system developed for "
        "research and educational purposes. This report has been generated automatically "
        "and has NOT been reviewed or validated by a licensed medical professional. "
        "The information contained herein does NOT constitute a medical diagnosis, "
        "treatment recommendation, or substitute for professional medical judgment. "
        "AI-generated findings may contain errors and should ALWAYS be correlated with "
        "clinical history, symptoms, and expert radiological interpretation before any "
        "clinical decision is made. The developers assume no liability for clinical "
        "decisions made based on this output.",
        disclaimer_style
    ))

    # ── Build ─────────────────────────────────────────────────────────────
    doc.build(elements)
    buffer.seek(0)
    return buffer.read()


# ─────────────────────────────────────────────────────────────────────────────
# UI COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────

def render_header():
    st.markdown("""
    <div class="neuroscan-header">
      <div class="neuroscan-logo">🧠</div>
      <div>
        <div class="neuroscan-title">NeuroScan AI</div>
        <div class="neuroscan-subtitle">Clinical Brain MRI Analysis Platform · v2.0</div>
      </div>
      <div class="neuroscan-badge">
        <span>EfficientNetB0 · Grad-CAM<br>MC Dropout · TTA Ensemble</span>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_metric_card(title, value, sub="", color="#4a9eff"):
    st.markdown(f"""
    <div class="clinical-card">
      <h3>{title}</h3>
      <div class="metric-large" style="color:{color}">{value}</div>
      <div style="color:#5b8db8;font-size:0.78rem;margin-top:0.2rem">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def render_confidence_bar(label, value, color, max_w=100):
    pct = value * 100
    st.markdown(f"""
    <div style="margin-bottom:0.6rem">
      <div style="display:flex;justify-content:space-between;margin-bottom:2px">
        <span style="color:#c8d8e8;font-size:0.82rem">{label}</span>
        <span style="color:{color};font-size:0.82rem;font-weight:600">{pct:.1f}%</span>
      </div>
      <div class="conf-bar-outer">
        <div class="conf-bar-fill" style="width:{pct:.1f}%;background:{color}"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_diagnosis_panel(results: dict):
    pred = results["prediction"]
    label = pred["label"]
    conf  = pred["confidence"]
    risk  = pred["risk_level"]
    risk_color = pred["risk_color"]

    panel_class = "diagnosis-negative" if label == "No Tumor" else "diagnosis-positive"
    st.markdown(f"""
    <div class="{panel_class}">
      <p class="diagnosis-label" style="color:{risk_color}">{label.upper()}</p>
      <p class="diagnosis-conf">Ensemble Confidence: <b>{conf*100:.2f}%</b></p>
      <span class="risk-badge" style="background:{risk_color}20;color:{risk_color};border:1px solid {risk_color}40">
        {risk} RISK
      </span>
    </div>
    """, unsafe_allow_html=True)


def fig_to_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def make_gradcam_figure(results: dict) -> plt.Figure:
    arrays = results["arrays"]
    pred   = results["prediction"]

    processed   = np.clip(arrays["processed"], 0, 255).astype(np.uint8)
    overlay_img = arrays["gradcam_overlay"]
    heatmap     = arrays["heatmap"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#0a0e1a")

    for ax in axes:
        ax.set_facecolor("#0d1b2a")
        for sp in ax.spines.values():
            sp.set_edgecolor("#1a2840")

    axes[0].imshow(processed)
    axes[0].set_title("Preprocessed MRI", color="#c8d8e8", fontsize=11, pad=8)
    axes[0].axis("off")

    axes[1].imshow(overlay_img)
    axes[1].set_title(
        f"Grad-CAM — {pred['label']} ({pred['confidence']*100:.1f}%)",
        color="#c8d8e8", fontsize=11, pad=8
    )
    axes[1].axis("off")

    cmap = LinearSegmentedColormap.from_list(
        "heatmap", ["#0a0e1a", "#1a3a8a", "#4a7aff", "#ffaa00", "#ff4a00"]
    )
    im = axes[2].imshow(heatmap, cmap=cmap, vmin=0, vmax=1)
    axes[2].set_title("Activation Heatmap", color="#c8d8e8", fontsize=11, pad=8)
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], shrink=0.8, label="Activation Intensity",
                 orientation="vertical")

    fig.suptitle(
        f"Gradient-weighted Class Activation Mapping (Grad-CAM) — {GRADCAM_LAYER}",
        color="#e8f4ff", fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    return fig


def make_probability_figure(results: dict) -> plt.Figure:
    probs = results["probabilities"]
    ens   = np.array(probs["ensemble"])
    std_p = np.array(probs["standard"])
    mc    = np.array(probs["mc_dropout"])
    tta   = np.array(probs["tta"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#0a0e1a")

    for ax in axes:
        ax.set_facecolor("#0d1b2a")
        ax.tick_params(colors="#5b8db8")
        ax.xaxis.label.set_color("#5b8db8")
        ax.yaxis.label.set_color("#5b8db8")
        for sp in ax.spines.values():
            sp.set_edgecolor("#1a2840")

    # Panel 1: Ensemble bar chart
    bar_colors = [CLASS_COLORS[cn] for cn in CLASS_NAMES]
    bars = axes[0].bar(CLASS_NAMES, ens * 100, color=bar_colors, edgecolor="#0a0e1a", width=0.5)
    for bar, val in zip(bars, ens):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val*100:.1f}%",
            ha="center", color="#e8f4ff", fontsize=9
        )
    axes[0].set_ylim(0, 110)
    axes[0].set_title("Ensemble Prediction Probabilities", color="#e8f4ff", fontsize=11)
    axes[0].set_ylabel("Probability (%)", color="#5b8db8")
    axes[0].grid(axis="y", alpha=0.2, color="#1a2840")

    # Panel 2: Multi-pipeline comparison
    x = np.arange(len(CLASS_NAMES))
    w = 0.2
    axes[1].bar(x - 1.5 * w, std_p * 100, w, label="Standard", color="#4a9eff", alpha=0.85)
    axes[1].bar(x - 0.5 * w, mc * 100,    w, label="MC Dropout", color="#ff8c00", alpha=0.85)
    axes[1].bar(x + 0.5 * w, tta * 100,   w, label="TTA",         color="#43A047", alpha=0.85)
    axes[1].bar(x + 1.5 * w, ens * 100,   w, label="Ensemble",    color="#E53935", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CLASS_NAMES, color="#c8d8e8")
    axes[1].set_ylim(0, 115)
    axes[1].set_title("Multi-Pipeline Comparison", color="#e8f4ff", fontsize=11)
    axes[1].set_ylabel("Probability (%)", color="#5b8db8")
    axes[1].legend(fontsize=8, labelcolor="#c8d8e8", facecolor="#0d1b2a",
                   edgecolor="#1a2840")
    axes[1].grid(axis="y", alpha=0.2, color="#1a2840")

    plt.tight_layout()
    return fig


def make_uncertainty_figure(results: dict) -> plt.Figure:
    unc = results["uncertainty"]
    per_class = np.array(unc["per_class"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0a0e1a")

    for ax in axes:
        ax.set_facecolor("#0d1b2a")
        ax.tick_params(colors="#5b8db8")
        for sp in ax.spines.values():
            sp.set_edgecolor("#1a2840")

    # Per-class std dev
    bar_colors = [CLASS_COLORS[cn] for cn in CLASS_NAMES]
    axes[0].bar(CLASS_NAMES, per_class, color=bar_colors, edgecolor="#0a0e1a", width=0.5)
    axes[0].axhline(0.05,  color="#ffaa00", ls="--", lw=1, label="Low threshold (0.05)")
    axes[0].axhline(0.12,  color="#E53935", ls="--", lw=1, label="High threshold (0.12)")
    axes[0].set_title("Per-Class Predictive Uncertainty (σ)", color="#e8f4ff", fontsize=11)
    axes[0].set_ylabel("Std Dev (MC Dropout)", color="#5b8db8")
    axes[0].legend(fontsize=8, labelcolor="#c8d8e8", facecolor="#0d1b2a")
    axes[0].grid(axis="y", alpha=0.2)

    # Uncertainty gauge
    mean_unc = unc["mean_std"]
    level    = unc["uncertainty_level"]
    gauge_color = (
        CLASS_COLORS["No Tumor"]  if level == "Low"
        else CLASS_COLORS["Meningioma"] if level == "Moderate"
        else CLASS_COLORS["Glioma"]
    )
    axes[1].barh(["Uncertainty"], [mean_unc], color=gauge_color, height=0.3)
    axes[1].axvline(0.05, color="#ffaa00", ls="--", lw=1)
    axes[1].axvline(0.12, color="#E53935", ls="--", lw=1)
    axes[1].set_xlim(0, max(0.20, mean_unc * 1.3))
    axes[1].set_title(
        f"Overall Uncertainty: {mean_unc:.4f} ({level})",
        color="#e8f4ff", fontsize=11
    )
    axes[1].tick_params(axis="y", colors="#5b8db8")
    axes[1].text(mean_unc, 0, f"  {mean_unc:.4f}", va="center", color="#e8f4ff", fontsize=10)

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("### 🧠 NeuroScan AI v2.0")
        st.markdown("---")

        # Model status
        model = get_model()
        if model is not None:
            st.success("✅ Model Loaded")
            try:
                n_params = model.count_params()
                st.caption(f"Parameters: {n_params:,}")
                st.caption(f"Input: {model.input_shape}")
            except Exception:
                pass
        else:
            err = st.session_state.get("model_error", "Unknown error")
            st.error(f"❌ Model not found")
            st.caption(f"Error: {err[:80]}")
            st.info("Upload your model file or set `NEUROSCAN_MODEL_PATH`.")
            model_upload = st.file_uploader(
                "Upload model (.keras/.h5)",
                type=["keras", "h5"],
                key="model_file"
            )
            if model_upload is not None:
                with open(MODEL_PATH, "wb") as f:
                    f.write(model_upload.read())
                st.cache_resource.clear()
                st.rerun()

        st.markdown("---")
        st.markdown("**System Information**")
        st.caption(f"TF: {tf.__version__}" if TF_AVAILABLE else "TF: Not available")
        gpus = tf.config.list_physical_devices("GPU") if TF_AVAILABLE else []
        st.caption(f"GPU: {'Yes (' + str(len(gpus)) + ')' if gpus else 'CPU Only'}")
        st.caption(f"Classes: {', '.join(CLASS_NAMES)}")

        st.markdown("---")
        st.markdown("**Pipeline Settings**")
        mc_n  = st.slider("MC Dropout Samples", 10, 50, MC_SAMPLES, 5)
        tta_n = st.slider("TTA Augmentations",  5,  20, TTA_STEPS,  5)

        st.markdown("---")
        st.markdown("**About**")
        st.caption(
            "NeuroScan AI performs binary and multi-class brain tumor "
            "classification using EfficientNetB0 with full explainability "
            "via Grad-CAM, uncertainty quantification via MC Dropout, and "
            "robustness via TTA ensemble."
        )
        st.markdown("---")
        st.caption("⚠️ For research/educational use only. Not a medical device.")

    return mc_n, tta_n


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

def main():
    render_header()
    mc_n, tta_n = render_sidebar()

    # ── Navigation tabs ───────────────────────────────────────────────────
    tabs = st.tabs([
        "📤 Upload & Analyse",
        "📊 Classification",
        "🔬 Grad-CAM",
        "🧬 Segmentation",
        "📈 Analytics",
        "📋 Clinical Report",
        "⬇️ Download PDF",
    ])

    # ─────────────────────────────────────────────────────────────────────
    # TAB 0 — UPLOAD & ANALYSE
    # ─────────────────────────────────────────────────────────────────────
    with tabs[0]:
        col_left, col_right = st.columns([1, 1], gap="large")

        with col_left:
            st.markdown('<div class="section-title">MRI Image Upload</div>', unsafe_allow_html=True)
            st.markdown("""
            <div class="upload-zone">
              <div class="upload-icon">📁</div>
              <div class="upload-text">Upload a brain MRI scan (JPEG, PNG, TIFF)</div>
            </div>
            """, unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Select MRI File",
                type=["jpg", "jpeg", "png", "tiff", "tif", "bmp"],
                key="mri_upload",
                label_visibility="collapsed",
            )

            if uploaded_file is not None:
                try:
                    pil_img = Image.open(uploaded_file).convert("RGB")
                    st.session_state["original_pil"]   = pil_img
                    st.session_state["uploaded_image"] = uploaded_file.name

                    st.image(pil_img, caption=f"Uploaded: {uploaded_file.name}",
                             use_container_width=True)

                    st.markdown(f"""
                    <div class="clinical-card">
                      <h3>Image Information</h3>
                      <table class="prob-table">
                        <tr><td>Filename</td><td>{uploaded_file.name}</td></tr>
                        <tr><td>Dimensions</td><td>{pil_img.width} × {pil_img.height} px</td></tr>
                        <tr><td>Mode</td><td>{pil_img.mode}</td></tr>
                        <tr><td>Size</td><td>{uploaded_file.size / 1024:.1f} KB</td></tr>
                      </table>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Failed to load image: {e}")

        with col_right:
            st.markdown('<div class="section-title">Analysis Pipeline</div>', unsafe_allow_html=True)

            st.markdown("""
            <div class="clinical-card">
              <h3>Inference Steps</h3>
              <div class="step-item"><span class="step-icon">1️⃣</span> Brain ROI extraction (Otsu thresholding)</div>
              <div class="step-item"><span class="step-icon">2️⃣</span> Standard forward pass prediction</div>
              <div class="step-item"><span class="step-icon">3️⃣</span> Monte Carlo Dropout uncertainty sampling</div>
              <div class="step-item"><span class="step-icon">4️⃣</span> Test-Time Augmentation ensemble</div>
              <div class="step-item"><span class="step-icon">5️⃣</span> Weighted ensemble aggregation</div>
              <div class="step-item"><span class="step-icon">6️⃣</span> Grad-CAM saliency map generation</div>
              <div class="step-item"><span class="step-icon">7️⃣</span> Lesion morphometric segmentation</div>
              <div class="step-item"><span class="step-icon">8️⃣</span> Clinical report compilation</div>
            </div>
            """, unsafe_allow_html=True)

            model = get_model()
            can_run = (
                st.session_state["original_pil"] is not None
                and model is not None
            )

            if not can_run:
                if model is None:
                    st.warning("⚠️ Model not loaded. Please upload your model file via the sidebar.")
                elif st.session_state["original_pil"] is None:
                    st.info("ℹ️ Please upload an MRI image to begin analysis.")

            if can_run:
                if st.button("🔬 Run Full Clinical Analysis", use_container_width=True, type="primary"):
                    with st.spinner("Running NeuroScan AI analysis pipeline..."):
                        progress = st.progress(0, text="Preprocessing image...")
                        try:
                            results = run_full_inference(model, st.session_state["original_pil"])
                            progress.progress(50, text="Generating visualisations...")

                            # Build figures
                            gcam_fig  = make_gradcam_figure(results)
                            prob_fig  = make_probability_figure(results)
                            unc_fig   = make_uncertainty_figure(results)
                            seg_fig   = render_segmentation_figure(
                                np.clip(results["arrays"]["processed"], 0, 255).astype(np.uint8),
                                results["arrays"]["mask"],
                                results["arrays"]["contours"],
                                results["segmentation"],
                                results["prediction"]["label"]
                            )
                            progress.progress(80, text="Generating clinical report...")

                            pdf_bytes = generate_clinical_pdf(results, st.session_state["original_pil"])
                            progress.progress(100, text="Complete!")

                            st.session_state["results"]       = results
                            st.session_state["gradcam_fig"]   = gcam_fig
                            st.session_state["prob_fig"]      = prob_fig
                            st.session_state["unc_fig"]       = unc_fig
                            st.session_state["seg_fig"]       = seg_fig
                            st.session_state["pdf_bytes"]     = pdf_bytes
                            st.session_state["analysis_done"] = True

                        except Exception as e:
                            st.error(f"Analysis failed: {e}")
                            st.code(traceback.format_exc())
                            progress.empty()

            # Quick result summary
            if st.session_state["analysis_done"] and st.session_state["results"] is not None:
                results = st.session_state["results"]
                pred = results["prediction"]
                st.markdown("---")
                st.markdown("**✅ Analysis Complete — Quick Summary**")
                render_diagnosis_panel(results)

                c1, c2, c3 = st.columns(3)
                with c1:
                    render_metric_card(
                        "Confidence", f"{pred['confidence']*100:.1f}%",
                        "Ensemble Score", pred["risk_color"]
                    )
                with c2:
                    render_metric_card(
                        "Uncertainty",
                        results["uncertainty"]["uncertainty_level"],
                        f"σ = {results['uncertainty']['mean_std']:.4f}",
                        "#4a9eff"
                    )
                with c3:
                    render_metric_card(
                        "Consensus",
                        f"{results['consensus']['agreement']*100:.0f}%",
                        "3-pipeline agreement",
                        "#43A047"
                    )

                st.info("👆 Navigate the tabs above to explore detailed results.")

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 — CLASSIFICATION
    # ─────────────────────────────────────────────────────────────────────
    with tabs[1]:
        if not st.session_state["analysis_done"]:
            st.info("Run analysis first from the 'Upload & Analyse' tab.")
            return

        results = st.session_state["results"]
        pred    = results["prediction"]
        probs   = results["probabilities"]

        st.markdown('<div class="section-title">Classification Results</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            render_diagnosis_panel(results)
            st.markdown("<br>", unsafe_allow_html=True)

            st.markdown("**Ensemble Class Probabilities**")
            ens_probs = probs["ensemble"]
            for i, (cls, prob) in enumerate(zip(CLASS_NAMES, ens_probs)):
                render_confidence_bar(cls, prob, CLASS_COLORS[cls])

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Pipeline Consensus**")
            cons = results["consensus"]
            st.markdown(f"""
            <div class="clinical-card">
              <table class="prob-table">
                <tr><th>Pipeline</th><th>Prediction</th></tr>
                <tr><td>Standard Forward</td><td>{cons['standard']}</td></tr>
                <tr><td>MC Dropout</td><td>{cons['mc_dropout']}</td></tr>
                <tr><td>TTA Ensemble</td><td>{cons['tta']}</td></tr>
                <tr><td><b>Final Ensemble</b></td><td><b>{pred['label']}</b></td></tr>
                <tr><td>Agreement</td><td>{cons['agreement']*100:.0f}%</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            if "prob_fig" in st.session_state and st.session_state["prob_fig"] is not None:
                st.image(
                    fig_to_bytes(st.session_state["prob_fig"]),
                    use_container_width=True
                )
                st.session_state["prob_fig"] = make_probability_figure(results)

            st.markdown("**Uncertainty Quantification**")
            if "unc_fig" in st.session_state and st.session_state["unc_fig"] is not None:
                st.image(
                    fig_to_bytes(st.session_state["unc_fig"]),
                    use_container_width=True
                )
                st.session_state["unc_fig"] = make_uncertainty_figure(results)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 — GRAD-CAM
    # ─────────────────────────────────────────────────────────────────────
    with tabs[2]:
        if not st.session_state["analysis_done"]:
            st.info("Run analysis first from the 'Upload & Analyse' tab.")
            return

        results = st.session_state["results"]

        st.markdown('<div class="section-title">Gradient-weighted Class Activation Mapping</div>',
                    unsafe_allow_html=True)

        st.markdown("""
        <div class="clinical-card">
          <h3>About Grad-CAM</h3>
          <p>Grad-CAM highlights the image regions that contributed most strongly to the model's prediction.
          Warmer colours (red/yellow) indicate higher activation — regions the model focused on for classification.
          This provides radiologists with visual evidence for AI decision transparency.</p>
        </div>
        """, unsafe_allow_html=True)

        if "gradcam_fig" in st.session_state and st.session_state["gradcam_fig"] is not None:
            fig = st.session_state["gradcam_fig"]
            st.image(fig_to_bytes(fig), use_container_width=True)
            st.session_state["gradcam_fig"] = make_gradcam_figure(results)

        col1, col2 = st.columns(2)
        with col1:
            render_metric_card(
                "Target Layer", GRADCAM_LAYER,
                "EfficientNetB0 final activation", "#4a9eff"
            )
        with col2:
            render_metric_card(
                "Predicted Class", results["prediction"]["label"],
                f"Confidence: {results['prediction']['confidence']*100:.2f}%",
                results["prediction"]["risk_color"]
            )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 — SEGMENTATION
    # ─────────────────────────────────────────────────────────────────────
    with tabs[3]:
        if not st.session_state["analysis_done"]:
            st.info("Run analysis first from the 'Upload & Analyse' tab.")
            return

        results = st.session_state["results"]
        seg     = results["segmentation"]

        st.markdown('<div class="section-title">Lesion Segmentation Analysis</div>',
                    unsafe_allow_html=True)

        st.markdown("""
        <div class="clinical-card">
          <h3>Segmentation Method</h3>
          <p>Lesion segmentation is performed using adaptive morphological analysis —
          CLAHE enhancement, adaptive thresholding, and connected component analysis.
          For production deployment, a trained Attention U-Net on BRATS 2021 data
          would provide higher clinical accuracy. Current method provides signal-level
          approximations for educational and research purposes.</p>
        </div>
        """, unsafe_allow_html=True)

        if "seg_fig" in st.session_state and st.session_state["seg_fig"] is not None:
            fig = st.session_state["seg_fig"]
            st.image(fig_to_bytes(fig), use_container_width=True)
            arrays = results["arrays"]
            seg_fig_new = render_segmentation_figure(
                np.clip(arrays["processed"], 0, 255).astype(np.uint8),
                arrays["mask"], arrays["contours"],
                seg, results["prediction"]["label"]
            )
            st.session_state["seg_fig"] = seg_fig_new

        col1, col2, col3 = st.columns(3)
        with col1:
            render_metric_card(
                "Lesion Area", f"{seg['tumor_area_pct']:.1f}%",
                f"≈ {seg['tumor_area_mm2']:.0f} mm²", "#E53935"
            )
        with col2:
            render_metric_card(
                "Location",
                seg["laterality"],
                seg["location"], "#4a9eff"
            )
        with col3:
            render_metric_card(
                "Regions",
                str(seg["num_regions"]),
                "distinct lesion regions", "#FB8C00"
            )

        st.markdown("""
        <div class="disclaimer-box">
          ⚠️ <b>Clinical Caveat:</b> Morphometric values are approximations based on
          adaptive signal processing on the normalised 224×224 image. They should NOT
          be used for direct clinical measurement. Validated neuroradiological tools
          with proper image calibration are required for clinical volumetry.
        </div>
        """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 4 — ANALYTICS DASHBOARD
    # ─────────────────────────────────────────────────────────────────────
    with tabs[4]:
        if not st.session_state["analysis_done"]:
            st.info("Run analysis first from the 'Upload & Analyse' tab.")
            return

        results = st.session_state["results"]
        pred    = results["prediction"]
        probs   = results["probabilities"]
        unc     = results["uncertainty"]
        cons    = results["consensus"]
        seg     = results["segmentation"]

        st.markdown('<div class="section-title">Clinical Analytics Dashboard</div>',
                    unsafe_allow_html=True)

        # Row 1 — Key metrics
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Diagnosis", pred["label"], pred["risk_level"] + " RISK", pred["risk_color"])
        with c2:
            render_metric_card("Confidence", f"{pred['confidence']*100:.1f}%", "Ensemble Score", "#4a9eff")
        with c3:
            render_metric_card("Uncertainty", unc["uncertainty_level"], f"σ = {unc['mean_std']:.4f}", "#FB8C00")
        with c4:
            render_metric_card("Consensus", f"{cons['agreement']*100:.0f}%", "Pipeline Agreement", "#43A047")

        st.markdown("---")

        # Row 2 — Probability visualisation
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Classification Probabilities**")
            ens_probs = probs["ensemble"]
            for i, (cls, prob) in enumerate(zip(CLASS_NAMES, ens_probs)):
                render_confidence_bar(cls, prob, CLASS_COLORS[cls])

        with col2:
            st.markdown("**Lesion Morphometrics**")
            st.markdown(f"""
            <div class="clinical-card">
              <table class="prob-table">
                <tr><th>Parameter</th><th>Value</th></tr>
                <tr><td>Lesion Area (slice)</td><td>{seg['tumor_area_pct']:.1f}%</td></tr>
                <tr><td>Approximate Area</td><td>≈ {seg['tumor_area_mm2']:.0f} mm²</td></tr>
                <tr><td>Pixel Count</td><td>{seg['tumor_pixels']:,} px</td></tr>
                <tr><td>Regions Detected</td><td>{seg['num_regions']}</td></tr>
                <tr><td>Location</td><td>{seg['location']}</td></tr>
                <tr><td>Laterality</td><td>{seg['laterality']}</td></tr>
                <tr><td>Pixel Spacing</td><td>≈ {seg['pixel_spacing_mm']:.2f} mm/px</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Row 3 — Pipeline comparison table
        st.markdown("**Ensemble Pipeline Comparison**")
        pipe_data = {
            "Pipeline":     ["Standard Forward", "MC Dropout", "TTA", "Ensemble"],
            "Glioma":       [f"{probs['standard'][0]*100:.1f}%", f"{probs['mc_dropout'][0]*100:.1f}%",
                              f"{probs['tta'][0]*100:.1f}%", f"{probs['ensemble'][0]*100:.1f}%"],
            "Meningioma":   [f"{probs['standard'][1]*100:.1f}%", f"{probs['mc_dropout'][1]*100:.1f}%",
                              f"{probs['tta'][1]*100:.1f}%", f"{probs['ensemble'][1]*100:.1f}%"],
            "No Tumor":     [f"{probs['standard'][2]*100:.1f}%", f"{probs['mc_dropout'][2]*100:.1f}%",
                              f"{probs['tta'][2]*100:.1f}%", f"{probs['ensemble'][2]*100:.1f}%"],
            "Pituitary":    [f"{probs['standard'][3]*100:.1f}%", f"{probs['mc_dropout'][3]*100:.1f}%",
                              f"{probs['tta'][3]*100:.1f}%", f"{probs['ensemble'][3]*100:.1f}%"],
            "Prediction":   [cons["standard"], cons["mc_dropout"], cons["tta"], pred["label"]],
        }
        import pandas as pd
        df = pd.DataFrame(pipe_data)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 5 — CLINICAL REPORT
    # ─────────────────────────────────────────────────────────────────────
    with tabs[5]:
        if not st.session_state["analysis_done"]:
            st.info("Run analysis first from the 'Upload & Analyse' tab.")
            return

        results = st.session_state["results"]
        pred    = results["prediction"]

        st.markdown('<div class="section-title">Clinical Report Summary</div>',
                    unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown(f"""
            <div class="clinical-card">
              <h3>NeuroScan AI — AI-Assisted Clinical Report</h3>
              <table class="prob-table">
                <tr><th>Field</th><th>Value</th></tr>
                <tr><td>Report ID</td><td>NS-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}</td></tr>
                <tr><td>Generated</td><td>{results['timestamp']}</td></tr>
                <tr><td>System</td><td>NeuroScan AI v2.0</td></tr>
                <tr><td>Model</td><td>EfficientNetB0</td></tr>
                <tr><td>Pipeline</td><td>Standard + MC Dropout + TTA</td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            # Interpretation
            interpretations = {
                "Glioma": (
                    "The AI system has identified imaging features consistent with glioma. "
                    "Gliomas are primary brain tumors arising from glial cells and range from "
                    "low-grade (WHO Grade I–II) to high-grade (Grade III–IV). Features such as "
                    "irregular enhancement and surrounding edema are clinically relevant. "
                    "Urgent neuro-oncology referral is recommended."
                ),
                "Meningioma": (
                    "Imaging features are consistent with meningioma — typically a slow-growing "
                    "extra-axial tumor arising from the meninges. Most are benign (WHO Grade I). "
                    "Characteristic features include a dural tail sign and homogeneous enhancement. "
                    "Neurosurgical consultation is recommended."
                ),
                "No Tumor": (
                    "No imaging features consistent with intracranial neoplasm were identified. "
                    "The MRI sequence appears within normal limits for the evaluated parameters. "
                    "Routine clinical follow-up is advised. Clinical symptoms should continue "
                    "to guide management decisions."
                ),
                "Pituitary": (
                    "Imaging features are consistent with a pituitary region lesion. "
                    "Endocrinological evaluation for hormonal hypersecretion and visual field "
                    "assessment for optic chiasm compression are recommended. "
                    "Neuro-endocrinology referral is indicated."
                ),
            }

            recs = {
                "Glioma":     "Urgent neuro-oncology referral. Consider MR spectroscopy, perfusion imaging, and tissue sampling.",
                "Meningioma": "Neurosurgical consultation. Consider contrast-enhanced MRI and visual field assessment.",
                "No Tumor":   "Routine monitoring. Correlate with clinical presentation and symptoms.",
                "Pituitary":  "Endocrinology and neurosurgery referral. Pituitary hormone panel and visual field testing.",
            }

            st.markdown("**AI Clinical Interpretation**")
            st.markdown(f"""
            <div class="clinical-card">
              <p style="color:#c8d8e8;line-height:1.6">
                {interpretations.get(pred['label'], 'N/A')}
              </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**Clinical Recommendation**")
            st.markdown(f"""
            <div class="clinical-card" style="border-left:4px solid {pred['risk_color']}">
              <p style="color:#e8f4ff">{recs.get(pred['label'], 'Clinical correlation recommended.')}</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            render_diagnosis_panel(results)
            st.markdown("<br>", unsafe_allow_html=True)

            seg = results["segmentation"]
            st.markdown("**Morphometrics**")
            render_metric_card("Lesion Area", f"{seg['tumor_area_pct']:.1f}%",
                               f"≈ {seg['tumor_area_mm2']:.0f} mm²", "#E53935")
            render_metric_card("Location", seg["laterality"], seg["location"], "#4a9eff")

        st.markdown("""
        <div class="disclaimer-box">
          <b>IMPORTANT DISCLAIMER:</b> NeuroScan AI is an experimental AI system for research
          and educational purposes. This report is NOT a medical diagnosis. All findings must
          be reviewed by a qualified radiologist or physician before clinical use.
        </div>
        """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 6 — PDF DOWNLOAD
    # ─────────────────────────────────────────────────────────────────────
    with tabs[6]:
        if not st.session_state["analysis_done"]:
            st.info("Run analysis first from the 'Upload & Analyse' tab.")
            return

        st.markdown('<div class="section-title">Download Clinical Report</div>',
                    unsafe_allow_html=True)

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("""
            <div class="clinical-card">
              <h3>Report Contents</h3>
              <div class="step-item">✅ Report ID and Timestamp</div>
              <div class="step-item">✅ Primary AI Diagnosis</div>
              <div class="step-item">✅ Ensemble Confidence</div>
              <div class="step-item">✅ Risk Level Assessment</div>
              <div class="step-item">✅ Full Class Probabilities</div>
              <div class="step-item">✅ Pipeline Consensus Table</div>
              <div class="step-item">✅ Uncertainty Quantification</div>
              <div class="step-item">✅ Lesion Morphometrics</div>
              <div class="step-item">✅ Clinical Interpretation</div>
              <div class="step-item">✅ Clinical Recommendations</div>
              <div class="step-item">✅ Technical Appendix</div>
              <div class="step-item">✅ Regulatory Disclaimer</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            if st.session_state["pdf_bytes"] is not None:
                results = st.session_state["results"]
                pred    = results["prediction"]
                filename = (
                    f"NeuroScan_Report_{pred['label_raw']}_"
                    f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                )

                st.download_button(
                    label="📥 Download Full Clinical Report (PDF)",
                    data=st.session_state["pdf_bytes"],
                    file_name=filename,
                    mime="application/pdf",
                    use_container_width=True,
                    type="primary",
                )

                st.markdown("""
                <div class="disclaimer-box" style="margin-top:1rem">
                  The PDF report is formatted for A4 paper with hospital-grade
                  typography. Compatible with all standard PDF readers.
                </div>
                """, unsafe_allow_html=True)

                # Regenerate button
                if st.button("🔄 Regenerate Report", use_container_width=True):
                    with st.spinner("Regenerating PDF..."):
                        try:
                            pdf_bytes = generate_clinical_pdf(
                                st.session_state["results"],
                                st.session_state["original_pil"]
                            )
                            st.session_state["pdf_bytes"] = pdf_bytes
                            st.success("✅ Report regenerated!")
                        except Exception as e:
                            st.error(f"PDF generation failed: {e}")

            else:
                st.warning("PDF not available. Please re-run the analysis.")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
