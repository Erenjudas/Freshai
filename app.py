from __future__ import annotations

"""FreshAI — friendly food freshness screening and inventory assistant.

Single-file Streamlit application.

Required runtime assets (keep alongside this file):
    model/freshai.onnx       (or model/freshlens.onnx)
    model/labels.json

Optional research asset:
    research_results/test_metrics.json

Install:
    pip install streamlit onnxruntime numpy pillow pandas
Run:
    streamlit run FreshAI_app.py

The live explanation uses ONNX occlusion sensitivity. The Phase 5 Grad-CAM,
Integrated Gradients and SmoothGrad results are displayed as offline research
results; they are not falsely presented as explanations for the current upload.
"""

import io
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageFilter

try:
    import onnxruntime as ort
except ImportError as exc:  # Friendly message is shown in the app.
    ort = None
    ONNX_IMPORT_ERROR = str(exc)
else:
    ONNX_IMPORT_ERROR = None


# -----------------------------------------------------------------------------
# 1. APP SETTINGS + VISUAL IDENTITY
# -----------------------------------------------------------------------------
# Streamlit executes this file as a script, where __file__ exists.
# The fallback also makes the app safe to inspect/run from a notebook cell.
try:
    APP_DIR = Path(__file__).resolve().parent
except NameError:
    APP_DIR = Path.cwd().resolve()

st.set_page_config(
    page_title="FreshAI | Food Freshness Assistant",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME = {
    "cream": "#FAF7F2",
    "white": "#FFFFFF",
    "border": "#E5DFD3",
    "green": "#1F7A4D",
    "green_dark": "#155B39",
    "green_soft": "#EAF3EC",
    "coral": "#D95338",
    "coral_soft": "#FCECE7",
    "gold": "#C48A32",
    "gold_soft": "#F8F0DF",
    "ink": "#26332C",
    "muted": "#758078",
    "soft": "#F2EEE7",
}

st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:ital,wght@0,400;0,500;0,600;1,400;1,500&display=swap');

      :root {{
        --fa-cream: {THEME['cream']};
        --fa-white: {THEME['white']};
        --fa-border: {THEME['border']};
        --fa-green: {THEME['green']};
        --fa-green-dark: {THEME['green_dark']};
        --fa-green-soft: {THEME['green_soft']};
        --fa-coral: {THEME['coral']};
        --fa-coral-soft: {THEME['coral_soft']};
        --fa-gold: {THEME['gold']};
        --fa-gold-soft: {THEME['gold_soft']};
        --fa-ink: {THEME['ink']};
        --fa-muted: {THEME['muted']};
        --fa-soft: {THEME['soft']};
      }}
      html, body, [class*="css"] {{
        font-family: 'IBM Plex Sans', sans-serif;
        color: var(--fa-ink);
      }}
      .stApp {{ background: var(--fa-cream); }}
      [data-testid="stHeader"] {{ background: rgba(250,247,242,.88); }}
      .block-container {{ max-width: 1320px; padding-top: 1.35rem; padding-bottom: 3rem; }}
      h1, h2, h3 {{ color: var(--fa-ink); letter-spacing: -.025em; }}
      h1, .fa-display {{ font-family: 'IBM Plex Serif', Georgia, serif !important; }}
      h1 {{ font-size: clamp(2.45rem, 4vw, 3.45rem) !important; font-weight: 500 !important; }}
      h2 {{ font-family: 'IBM Plex Serif', Georgia, serif !important; font-weight: 500 !important; }}
      h3 {{ font-weight: 600 !important; }}
      p, li, label, .stMarkdown {{ color: var(--fa-ink); }}
      [data-testid="stSidebar"] {{ background: #F3EFE7; border-right: 1px solid var(--fa-border); }}
      [data-testid="stSidebar"] .block-container {{ padding-top: 1.4rem; }}
      [data-testid="stTabs"] button {{ font-family: 'IBM Plex Sans', sans-serif; font-weight: 600; }}
      [data-testid="stTabs"] button[aria-selected="true"] {{ color: var(--fa-green) !important; }}
      [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: var(--fa-green) !important; }}
      [data-testid="stFileUploader"] section {{ background: #fffdfa; border: 1px dashed #B9C9BA; border-radius: 16px; }}
      [data-testid="stCameraInput"] {{ border-radius: 16px; overflow: hidden; }}
      .stButton > button, .stDownloadButton > button {{
        border-radius: 12px; border: 1px solid var(--fa-border); font-weight: 600;
        min-height: 2.75rem; transition: all .18s ease;
      }}
      .stButton > button[kind="primary"] {{ background: var(--fa-green); border-color: var(--fa-green); color: white; }}
      .stButton > button[kind="primary"]:hover {{ background: var(--fa-green-dark); border-color: var(--fa-green-dark); }}
      .stMetric {{ background: var(--fa-white); border: 1px solid var(--fa-border); border-radius: 15px; padding: 13px 15px; }}
      [data-testid="stMetricLabel"] {{ color: var(--fa-muted); font-size: .84rem; }}
      [data-testid="stMetricValue"] {{ color: var(--fa-ink); font-family: 'IBM Plex Mono', monospace; font-size: 1.55rem; }}
      [data-testid="stDataFrame"] {{ border: 1px solid var(--fa-border); border-radius: 13px; overflow: hidden; }}
      .fa-hero {{
        background: linear-gradient(112deg, #fff 0%, #F5F3E9 54%, #EAF3EC 100%);
        border: 1px solid var(--fa-border); border-radius: 23px; padding: 1.65rem 1.8rem;
        box-shadow: 0 8px 28px rgba(49,66,52,.045); margin-bottom: 1.1rem;
      }}
      .fa-eyebrow {{ color: var(--fa-green); font-size: .75rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }}
      .fa-title {{ font-family: 'IBM Plex Serif', Georgia, serif; font-size: clamp(2.5rem, 4vw, 3.65rem); line-height: 1.05; color: var(--fa-ink); margin: .3rem 0 .55rem; }}
      .fa-title em {{ color: var(--fa-green); font-weight: 400; }}
      .fa-subtitle {{ color: #65736A; font-size: 1.02rem; max-width: 720px; line-height: 1.6; }}
      .fa-chip {{ display: inline-block; padding: .38rem .72rem; border-radius: 999px; font-size: .76rem; font-weight: 700; background: var(--fa-green-soft); color: var(--fa-green-dark); border: 1px solid #D5E5D8; }}
      .fa-card {{ background: var(--fa-white); border: 1px solid var(--fa-border); border-radius: 17px; padding: 1.1rem 1.2rem; }}
      .fa-card-title {{ color: var(--fa-ink); font-weight: 700; font-size: 1rem; margin-bottom: .35rem; }}
      .fa-muted {{ color: var(--fa-muted); font-size: .88rem; line-height: 1.55; }}
      .fa-mono {{ font-family: 'IBM Plex Mono', monospace; font-variant-numeric: tabular-nums; }}
      .fa-stage {{ display: inline-block; border-radius: 999px; padding: .43rem .83rem; font-weight: 700; font-size: .82rem; }}
      .fa-fresh {{ color: #17623D; background: #E6F3E9; border: 1px solid #C9E4D0; }}
      .fa-semi {{ color: #805A16; background: #F8F0DF; border: 1px solid #EBDDBB; }}
      .fa-rotten {{ color: #A73D2A; background: #FCECE7; border: 1px solid #F1D0C7; }}
      .fa-review {{ background: #FFF3E8; border: 1px solid #EED2B2; border-radius: 14px; padding: .9rem 1rem; color: #805018; }}
      .fa-success {{ background: #EAF3EC; border: 1px solid #CFE1D2; border-radius: 14px; padding: .9rem 1rem; color: #245C3D; }}
      .fa-step {{ background: var(--fa-white); border: 1px solid var(--fa-border); border-radius: 14px; padding: .9rem; height: 100%; }}
      .fa-step-num {{ display: inline-grid; place-items: center; width: 27px; height: 27px; border-radius: 50%; background: var(--fa-green-soft); color: var(--fa-green); font-family: 'IBM Plex Mono', monospace; font-size: .8rem; font-weight: 700; margin-bottom: .55rem; }}
      .fa-small-label {{ color: var(--fa-muted); font-size: .76rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 700; }}
      .fa-disclaimer {{ color: #6D756E; font-size: .78rem; line-height: 1.5; border-top: 1px solid var(--fa-border); padding-top: .8rem; margin-top: 1rem; }}
      .fa-bar-row {{ margin: .55rem 0 .7rem; }}
      .fa-bar-head {{ display:flex; justify-content:space-between; gap:1rem; font-size:.87rem; margin-bottom:.28rem; }}
      .fa-bar-track {{ height: 10px; width:100%; background:#EEEAE2; border-radius:999px; overflow:hidden; }}
      .fa-bar-fill {{ height:10px; border-radius:999px; }}
      div[data-testid="stExpander"] {{ background: rgba(255,255,255,.75); border: 1px solid var(--fa-border); border-radius: 13px; }}
      .fa-footer {{ color: var(--fa-muted); font-size: .78rem; text-align: center; padding: 1.4rem 0 .3rem; }}
      @media (max-width: 700px) {{ .fa-hero {{ padding: 1.2rem; }} .block-container {{ padding-left: 1rem; padding-right: 1rem; }} }}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 2. MODEL + LABEL ASSET DISCOVERY
# -----------------------------------------------------------------------------
def first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists() and path.is_file():
            return path
    return None


MODEL_PATH = first_existing([
    Path(os.getenv("FRESHAI_MODEL_PATH", "")) if os.getenv("FRESHAI_MODEL_PATH") else APP_DIR / "model" / "freshai.onnx",
    APP_DIR / "model" / "freshlens.onnx",
    # Directly support the Phase 4 Kaggle release folder.
    APP_DIR / "freshlens_release" / "freshai.onnx",
    APP_DIR / "freshlens_release" / "freshlens.onnx",
    APP_DIR / "freshai.onnx",
    APP_DIR / "freshlens.onnx",
])
LABELS_PATH = first_existing([
    Path(os.getenv("FRESHAI_LABELS_PATH", "")) if os.getenv("FRESHAI_LABELS_PATH") else APP_DIR / "model" / "labels.json",
    APP_DIR / "freshlens_release" / "labels.json",
    APP_DIR / "labels.json",
])


@st.cache_resource(show_spinner="Loading the FreshAI model...")
def load_model_assets(model_path_text: str, labels_path_text: str) -> dict[str, Any]:
    if ort is None:
        raise RuntimeError(
            "ONNX Runtime is not installed. Add `onnxruntime` to your app requirements and redeploy. "
            f"Details: {ONNX_IMPORT_ERROR}"
        )
    model_path = Path(model_path_text)
    labels_path = Path(labels_path_text)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label file not found: {labels_path}")

    with labels_path.open("r", encoding="utf-8") as file:
        labels = json.load(file)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    class_names = list(labels["class_names"])
    produce_names = list(labels["produce_names"])
    stage_names = list(labels["stage_names"])
    if len(class_names) != 24 or len(produce_names) != 8 or len(stage_names) != 3:
        raise ValueError(
            "FreshAI expects 24 joint classes, 8 produce types and 3 freshness stages. "
            "Please use the labels.json exported with your trained model."
        )

    calibration = labels.get("calibration", {})
    temperature = float(calibration.get("temperature", 1.0))
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("The calibration temperature in labels.json is invalid.")

    policy = labels.get("inspection_policy", {})
    low_conf_threshold = float(policy.get("flag_if_stage_confidence_below", 0.65))
    rotten_threshold = float(policy.get("flag_if_rotten_probability_at_least", 0.5))

    class_produce_ids: list[int] = []
    class_stage_ids: list[int] = []
    # Match stage suffixes from longest to shortest (e.g. Semi-Fresh before Fresh).
    stages_long_first = sorted(stage_names, key=len, reverse=True)
    for class_name in class_names:
        match = None
        for stage in stages_long_first:
            suffix = "_" + stage
            if class_name.endswith(suffix):
                produce = class_name[: -len(suffix)]
                if produce in produce_names:
                    match = (produce, stage)
                    break
        if match is None:
            raise ValueError(f"Cannot parse joint class name: {class_name}")
        class_produce_ids.append(produce_names.index(match[0]))
        class_stage_ids.append(stage_names.index(match[1]))

    image_size = int(labels.get("image_size", 224))
    mean = np.asarray(labels.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(labels.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    if image_size != 224:
        raise ValueError(f"This app currently expects 224x224 model inputs, labels specify {image_size}.")
    if mean.shape != (3,) or std.shape != (3,) or np.any(std <= 0):
        raise ValueError("Image normalization values in labels.json are invalid.")

    return {
        "session": session,
        "input_name": input_meta.name,
        "output_name": output_meta.name,
        "labels": labels,
        "class_names": class_names,
        "produce_names": produce_names,
        "stage_names": stage_names,
        "class_produce_ids": np.asarray(class_produce_ids, dtype=np.int64),
        "class_stage_ids": np.asarray(class_stage_ids, dtype=np.int64),
        "temperature": temperature,
        "low_conf_threshold": low_conf_threshold,
        "rotten_threshold": rotten_threshold,
        "image_size": image_size,
        "mean": mean,
        "std": std,
        "model_path": str(model_path),
    }


def preprocess_image(image: Image.Image, assets: dict[str, Any]) -> tuple[np.ndarray, Image.Image]:
    """Match training evaluation preprocessing: Resize(256), CenterCrop(224), RGB, ImageNet norm."""
    image = image.convert("RGB")
    width, height = image.size
    resize_short = 256
    if width <= height:
        resized_width = resize_short
        resized_height = int(height * resize_short / width)
    else:
        resized_height = resize_short
        resized_width = int(width * resize_short / height)
    image = image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.BILINEAR,
    )
    crop_size = assets["image_size"]
    left = int(round((resized_width - crop_size) / 2.0))
    top = int(round((resized_height - crop_size) / 2.0))
    model_crop = image.crop((left, top, left + crop_size, top + crop_size))

    array = np.asarray(model_crop, dtype=np.float32) / 255.0
    normalized = (array - assets["mean"]) / assets["std"]
    tensor = np.transpose(normalized, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor, dtype=np.float32), model_crop


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64) / float(temperature)
    values -= np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(values)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def aggregate_probabilities(joint_probabilities: np.ndarray, assets: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    produce_probs = np.zeros(len(assets["produce_names"]), dtype=np.float64)
    stage_probs = np.zeros(len(assets["stage_names"]), dtype=np.float64)
    for class_id, probability in enumerate(joint_probabilities):
        produce_probs[assets["class_produce_ids"][class_id]] += float(probability)
        stage_probs[assets["class_stage_ids"][class_id]] += float(probability)
    return produce_probs, stage_probs


def infer_tensor(tensor: np.ndarray, assets: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    outputs = assets["session"].run(
        [assets["output_name"]],
        {assets["input_name"]: np.ascontiguousarray(tensor, dtype=np.float32)},
    )
    logits = np.asarray(outputs[0], dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != len(assets["class_names"]):
        raise ValueError(f"Unexpected model output shape: {logits.shape}")
    joint_probs = softmax(logits, assets["temperature"])[0]
    produce_probs, stage_probs = aggregate_probabilities(joint_probs, assets)
    return joint_probs, produce_probs, stage_probs


def predict_image(tensor: np.ndarray, assets: dict[str, Any]) -> dict[str, Any]:
    joint_probs, produce_probs, stage_probs = infer_tensor(tensor, assets)
    produce_index = int(np.argmax(produce_probs))
    stage_index = int(np.argmax(stage_probs))
    rotten_index = assets["stage_names"].index("Rotten")
    stage_confidence = float(stage_probs[stage_index])
    rotten_probability = float(stage_probs[rotten_index])
    low_confidence = stage_confidence < assets["low_conf_threshold"]
    high_rotten_probability = rotten_probability >= assets["rotten_threshold"]

    return {
        "produce": assets["produce_names"][produce_index],
        "stage": assets["stage_names"][stage_index],
        "produce_confidence": float(produce_probs[produce_index]),
        "stage_confidence": stage_confidence,
        "produce_probabilities": {name: float(produce_probs[i]) for i, name in enumerate(assets["produce_names"])},
        "stage_probabilities": {name: float(stage_probs[i]) for i, name in enumerate(assets["stage_names"])},
        "rotten_probability": rotten_probability,
        "inspection_flag": bool(low_confidence or high_rotten_probability),
        "low_confidence_review": bool(low_confidence),
        "high_rotten_review": bool(high_rotten_probability),
        "joint_prediction": assets["class_names"][int(np.argmax(joint_probs))],
    }


# -----------------------------------------------------------------------------
# 3. LIVE EXPLANATION: ONNX OCCLUSION SENSITIVITY
# -----------------------------------------------------------------------------
def make_occlusion_map(tensor: np.ndarray, assets: dict[str, Any], target_stage: str) -> tuple[Image.Image, dict[str, float]]:
    """Hide small image patches and measure how much the target-stage score changes.

    A zero patch in normalized input space represents the ImageNet mean colour.
    This is a gradient-free, ONNX-compatible explanation of model sensitivity.
    """
    _, _, base_stage_probs = infer_tensor(tensor, assets)
    target_index = assets["stage_names"].index(target_stage)
    base_score = float(base_stage_probs[target_index])

    image_size = assets["image_size"]
    cells = 6
    patch_size = int(np.ceil(image_size / cells))
    starts = np.linspace(0, image_size - patch_size, cells).round().astype(int)
    attribution = np.zeros((image_size, image_size), dtype=np.float32)
    patch_drops: list[float] = []

    for top in starts:
        for left in starts:
            masked = tensor.copy()
            masked[:, :, top : top + patch_size, left : left + patch_size] = 0.0
            _, _, masked_stage_probs = infer_tensor(masked, assets)
            score_drop = base_score - float(masked_stage_probs[target_index])
            positive_drop = max(0.0, score_drop)
            attribution[top : top + patch_size, left : left + patch_size] = positive_drop
            patch_drops.append(score_drop)

    # Smooth block edges, then normalize for display. If no region produces a
    # measurable positive score drop, show the original image rather than a
    # misleading full-image heat colour.
    raw_max = float(np.max(attribution)) if attribution.size else 0.0
    original_rgb = Image.fromarray(np.uint8(np.clip(tensor_to_rgb(tensor, assets), 0, 255)), mode="RGB")
    has_signal = raw_max > 1e-6
    if has_signal:
        attribution_image = Image.fromarray(
            np.uint8(np.clip(attribution, 0, None) * 255.0 / (raw_max + 1e-8))
        )
        attribution_image = attribution_image.filter(ImageFilter.GaussianBlur(radius=8))
        heat = np.asarray(attribution_image, dtype=np.float32) / 255.0
        heat_max = float(heat.max())
        if heat_max > 0:
            heat /= heat_max

        # A small custom botanical heat scale: pale yellow -> orchard orange -> deep coral.
        stops = np.asarray([
            [250, 247, 220],
            [242, 190, 91],
            [225, 112, 64],
            [165, 50, 40],
        ], dtype=np.float32)
        scaled = np.clip(heat, 0, 1) * (len(stops) - 1)
        low = np.floor(scaled).astype(int)
        high = np.minimum(low + 1, len(stops) - 1)
        mix = (scaled - low)[..., None]
        colours = stops[low] * (1.0 - mix) + stops[high] * mix
        heat_rgb = Image.fromarray(np.uint8(np.clip(colours, 0, 255)), mode="RGB")
        overlay = Image.blend(original_rgb, heat_rgb, alpha=0.40)
    else:
        overlay = original_rgb

    info = {
        "base_score": base_score,
        "largest_patch_drop": float(max(patch_drops)) if patch_drops else 0.0,
        "mean_patch_drop": float(np.mean(patch_drops)) if patch_drops else 0.0,
        "patches_checked": float(len(patch_drops)),
        "has_signal": has_signal,
    }
    return overlay, info


def tensor_to_rgb(tensor: np.ndarray, assets: dict[str, Any]) -> np.ndarray:
    array = tensor[0].transpose(1, 2, 0) * assets["std"] + assets["mean"]
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


# -----------------------------------------------------------------------------
# 4. FRIENDLY LANGUAGE + CHART HELPERS
# -----------------------------------------------------------------------------
def stage_class(stage: str) -> str:
    return {"Fresh": "fa-fresh", "Semi-Fresh": "fa-semi", "Rotten": "fa-rotten"}.get(stage, "fa-semi")


def stage_colour(stage: str) -> str:
    return {"Fresh": THEME["green"], "Semi-Fresh": THEME["gold"], "Rotten": THEME["coral"]}.get(stage, THEME["green"])


def simple_result_text(stage: str) -> str:
    if stage == "Fresh":
        return "The photo looks most like Fresh produce in the images used to train FreshAI. Keep it stored as usual and check it again later."
    if stage == "Semi-Fresh":
        return "The photo looks most like produce that is starting to lose freshness. Check it closely and consider using it sooner if it looks and smells normal."
    return "The photo looks most like the Rotten examples in the training images. Check the item carefully and follow safe food-handling guidance. Do not use this AI result alone to decide whether food is safe."


def probability_bars(probabilities: dict[str, float], kind: str = "stage") -> None:
    for label, value in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        colour = stage_colour(label) if kind == "stage" else THEME["green"]
        st.markdown(
            f"""
            <div class="fa-bar-row">
              <div class="fa-bar-head"><span>{label}</span><strong class="fa-mono">{value:.1%}</strong></div>
              <div class="fa-bar-track"><div class="fa-bar-fill" style="width:{max(0,min(100,value*100)):.2f}%;background:{colour};"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def load_optional_test_metrics() -> dict[str, Any] | None:
    candidates = [
        APP_DIR / "research_results" / "test_metrics.json",
        APP_DIR / "test_metrics.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
                return data if isinstance(data, dict) else None
            except Exception:
                return None
    return None


# -----------------------------------------------------------------------------
# 5. SIDEBAR + HERO
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:.65rem;margin-bottom:1rem;">
          <div style="width:42px;height:42px;border-radius:14px;background:{THEME['green_soft']};display:grid;place-items:center;font-size:1.35rem;">🍃</div>
          <div><div style="font-family:'IBM Plex Serif',serif;font-size:1.45rem;font-weight:600;">FreshAI</div>
          <div style="color:{THEME['muted']};font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;">Food science × AI</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Your food, easier to understand")
    st.write("Take a clear photo of one fruit or vegetable. FreshAI will show its closest visible freshness match.")
    st.markdown(
        f"<div class='fa-card' style='padding:.8rem;'>"
        f"<div class='fa-small-label'>What it can do</div>"
        f"<div style='font-size:.88rem;line-height:1.7;margin-top:.35rem;'>✓ Identify 8 produce types<br>✓ Estimate 3 visible freshness stages<br>✓ Show a visual explanation<br>✓ Help organise a food list</div></div>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.caption("FreshAI is a research prototype. It cannot test germs, certify food safety or predict a proven expiry date.")

st.markdown(
    """
    <div class="fa-hero">
      <div class="fa-eyebrow">BIOFUSION · FOOD SCIENCE + ARTIFICIAL INTELLIGENCE</div>
      <div class="fa-title">Fresh food. <em>Clearer choices.</em></div>
      <div class="fa-subtitle">A simple photo-based assistant that helps you understand the visible freshness of fruits and vegetables — with clear results, helpful explanations and an easy food list.</div>
      <div style="margin-top:1rem;display:flex;gap:.55rem;flex-wrap:wrap;">
        <span class="fa-chip">One AI model · EfficientNet-B0</span>
        <span class="fa-chip">8 kinds of produce</span>
        <span class="fa-chip">3 visible freshness stages</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load model. Do not prevent the About tab from explaining missing assets.
try:
    if MODEL_PATH is None or LABELS_PATH is None:
        missing = []
        if MODEL_PATH is None:
            missing.append("model/freshai.onnx")
        if LABELS_PATH is None:
            missing.append("model/labels.json")
        raise FileNotFoundError("Missing required model asset(s): " + ", ".join(missing))
    assets = load_model_assets(str(MODEL_PATH), str(LABELS_PATH))
    model_ready = True
except Exception as load_error:
    assets = None
    model_ready = False
    st.error(f"FreshAI could not load its model: {load_error}")
    st.info("Place the ONNX model and its matching labels.json in a folder named `model` beside this app file.")

if "freshai_inventory" not in st.session_state:
    st.session_state.freshai_inventory = []
if "freshai_last_result" not in st.session_state:
    st.session_state.freshai_last_result = None
if "freshai_last_tensor" not in st.session_state:
    st.session_state.freshai_last_tensor = None
if "freshai_last_crop" not in st.session_state:
    st.session_state.freshai_last_crop = None
if "freshai_last_xai" not in st.session_state:
    st.session_state.freshai_last_xai = None


# -----------------------------------------------------------------------------
# 6. MAIN USER VIEWS
# -----------------------------------------------------------------------------
scan_tab, inventory_tab, explain_tab, research_tab = st.tabs([
    "🍎  Check food",
    "🧺  My food list",
    "🔎  Why AI said this",
    "🌱  Research & about",
])

with scan_tab:
    st.markdown("## Check a fruit or vegetable")
    st.markdown("<p class='fa-muted'>Use one item in the photo. A clear picture helps the AI make a better visual comparison.</p>", unsafe_allow_html=True)

    input_col, details_col = st.columns([1.15, 0.85], gap="large")
    with input_col:
        uploaded_file = st.file_uploader(
            "Choose a food photo",
            type=["jpg", "jpeg", "png", "webp"],
            help="Use a clear, unfiltered photo. Try to show the whole fruit or vegetable.",
            key="freshai_upload",
        )
        camera_file = st.camera_input("Or take a photo now", key="freshai_camera")
        image_file = camera_file if camera_file is not None else uploaded_file
        selected_image = None
        if image_file is not None:
            try:
                selected_image = Image.open(io.BytesIO(image_file.getvalue())).convert("RGB")
                st.image(selected_image, caption="Your selected photo", width=360)
            except Exception as image_error:
                st.error(f"I could not open this photo: {image_error}")

    with details_col:
        st.markdown("<div class='fa-card'><div class='fa-card-title'>A few details</div><div class='fa-muted'>These details help organise your food list. They are not used by the trained image model.</div></div>", unsafe_allow_html=True)
        purchase_date = st.date_input("When did you buy or receive it?", value=date.today(), key="freshai_purchase_date")
        storage_location = st.selectbox(
            "Where do you keep it?",
            ["On the counter", "In the fridge", "In the freezer", "Other / not sure"],
            key="freshai_storage",
        )
        quantity = st.number_input("How much do you have? (kg)", min_value=0.0, value=1.0, step=0.5, key="freshai_quantity")
        save_to_inventory = st.checkbox("Add this item to my food list", value=True)
        st.markdown("<div class='fa-disclaimer'>FreshAI looks at the photo only. It does not use the purchase date or storage choice to change its freshness prediction.</div>", unsafe_allow_html=True)

    run_col, hint_col = st.columns([.42, .58], vertical_alignment="center")
    with run_col:
        analyze_clicked = st.button(
            "Check this food  →",
            type="primary",
            use_container_width=True,
            disabled=(not model_ready or selected_image is None),
        )
    with hint_col:
        st.markdown("<span class='fa-muted'>Usually takes a few seconds. Your photo is processed for this result.</span>", unsafe_allow_html=True)

    if analyze_clicked and selected_image is not None and assets is not None:
        try:
            with st.spinner("Looking at the photo..."):
                tensor, model_crop = preprocess_image(selected_image, assets)
                result = predict_image(tensor, assets)
            st.session_state.freshai_last_result = result
            st.session_state.freshai_last_tensor = tensor
            st.session_state.freshai_last_crop = model_crop
            st.session_state.freshai_last_xai = None
            if save_to_inventory:
                st.session_state.freshai_inventory.append({
                    "Added on": date.today().isoformat(),
                    "Food": result["produce"],
                    "Visible freshness": result["stage"],
                    "AI score": f"{result['stage_confidence']:.1%}",
                    "Bought on": purchase_date.isoformat(),
                    "Storage place": storage_location,
                    "Amount (kg)": float(quantity),
                    "Check by hand": "Yes" if result["inspection_flag"] else "Not flagged",
                })
            st.rerun()
        except Exception as inference_error:
            st.error(f"FreshAI could not check this photo: {inference_error}")

    result = st.session_state.freshai_last_result
    if result is not None:
        st.divider()
        st.markdown("## Your FreshAI result")
        result_left, result_right = st.columns([.95, 1.05], gap="large")
        with result_left:
            crop_to_show = st.session_state.freshai_last_crop
            if crop_to_show is not None:
                st.image(crop_to_show, caption="Photo area used by the AI", width=320)
            st.markdown(
                f"<span class='fa-stage {stage_class(result['stage'])}'>{result['stage']}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(f"### {result['produce']}")
            st.write(simple_result_text(result["stage"]))
            if result["inspection_flag"]:
                reasons = []
                if result["low_confidence_review"]:
                    reasons.append("The AI score is not strong enough for a clear answer.")
                if result["high_rotten_review"]:
                    reasons.append("The Rotten score reached the manual-check line.")
                st.markdown(
                    "<div class='fa-review'><strong>Please check this item by hand.</strong><br>"
                    + " ".join(reasons)
                    + "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown("<div class='fa-success'><strong>No extra check was requested by the AI rules.</strong><br>Still use your own judgement and normal food-handling practices.</div>", unsafe_allow_html=True)
        with result_right:
            m1, m2 = st.columns(2)
            m1.metric("AI score for this stage", f"{result['stage_confidence']:.1%}")
            m2.metric("Rotten score", f"{result['rotten_probability']:.1%}")
            st.markdown("#### How the AI scored each freshness stage")
            probability_bars(result["stage_probabilities"], kind="stage")
            st.caption("These are model scores, not guaranteed chances that food is safe or unsafe.")
            with st.expander("See which food type scores were considered"):
                probability_bars(result["produce_probabilities"], kind="produce")
            with st.expander("What do these scores mean?"):
                st.write("FreshAI gives each possible answer a score. The highest score becomes the displayed result. A high score does not prove that the prediction is correct. The system asks for a hand check when its configured review rules are triggered.")


with inventory_tab:
    st.markdown("## My food list")
    st.markdown("<p class='fa-muted'>Keep track of the items you have checked in this session.</p>", unsafe_allow_html=True)
    inventory = st.session_state.freshai_inventory
    if inventory:
        inventory_df = pd.DataFrame(inventory)
        flagged_count = int((inventory_df["Check by hand"] == "Yes").sum())
        total_kg = float(inventory_df["Amount (kg)"].sum())
        different_foods = int(inventory_df["Food"].nunique())
        c1, c2, c3 = st.columns(3)
        c1.metric("Items checked", len(inventory_df))
        c2.metric("Need a hand check", flagged_count)
        c3.metric("Food types", different_foods)

        st.markdown("### Your checked items")
        st.dataframe(inventory_df, use_container_width=True, hide_index=True)
        stage_counts = inventory_df["Visible freshness"].value_counts().reindex(["Fresh", "Semi-Fresh", "Rotten"], fill_value=0)
        chart_df = pd.DataFrame({"Items": stage_counts})
        st.markdown("### Freshness overview")
        st.bar_chart(chart_df, height=230)
        st.caption(f"Approximate quantity recorded: {total_kg:g} kg. This is your own inventory information, not a model measurement.")
        download_bytes = inventory_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download my food list (CSV)", data=download_bytes, file_name="freshai_food_list.csv", mime="text/csv")
        if st.button("Clear this session's food list"):
            st.session_state.freshai_inventory = []
            st.rerun()
    else:
        st.markdown(
            "<div class='fa-card'><div class='fa-card-title'>Your list is empty</div><div class='fa-muted'>Check a fruit or vegetable first. You can choose to add it to this list after the AI gives its result.</div></div>",
            unsafe_allow_html=True,
        )


with explain_tab:
    st.markdown("## Why did the AI give this result?")
    st.markdown("<p class='fa-muted'>This view highlights parts of your photo that changed the AI's score when they were hidden.</p>", unsafe_allow_html=True)
    result = st.session_state.freshai_last_result
    tensor = st.session_state.freshai_last_tensor
    model_crop = st.session_state.freshai_last_crop
    if result is None or tensor is None or model_crop is None:
        st.info("Check a food photo first. Your visual explanation will appear here.")
    else:
        xai_left, xai_right = st.columns([1, 1], gap="large")
        with xai_left:
            st.image(model_crop, caption="Photo area checked by FreshAI", width=360)
        with xai_right:
            st.markdown(f"**FreshAI's result:** {result['produce']} · {result['stage']}")
            st.write("The explanation checks small areas of the picture one by one. It hides each area and checks how much the selected AI score changes.")
            generate_xai = st.button("Show what affected the AI score", type="primary", use_container_width=True)
            if generate_xai:
                try:
                    with st.spinner("Checking different parts of the picture..."):
                        overlay, xai_info = make_occlusion_map(tensor, assets, result["stage"])
                    st.session_state.freshai_last_xai = {"overlay": overlay, "info": xai_info}
                except Exception as xai_error:
                    st.error(f"The visual explanation could not be created: {xai_error}")

        xai_result = st.session_state.freshai_last_xai
        if xai_result is not None:
            st.divider()
            map_col, meaning_col = st.columns([1.1, .9], gap="large")
            with map_col:
                st.image(xai_result["overlay"], caption="Live AI focus map · warm colours show areas that changed the score more", width=440)
            with meaning_col:
                st.markdown("### How to read this picture")
                if xai_result["info"]["has_signal"]:
                    st.markdown("<div class='fa-card'><div style='font-weight:700;margin-bottom:.45rem;'>Warmer colours</div><div class='fa-muted'>Hiding these areas lowered the selected AI score more in this test.</div><div style='height:9px;border-radius:99px;background:linear-gradient(90deg,#FAF7DC,#F2BE5B,#E17040,#A53228);margin:.6rem 0 1rem;'></div><div style='font-weight:700;margin-bottom:.45rem;'>Paler areas</div><div class='fa-muted'>Hiding these areas changed the selected score less.</div></div>", unsafe_allow_html=True)
                else:
                    st.info("The app did not find one clear area that changed this score more than the others. Try a brighter, closer photo with one item in view.")
                st.metric("Score before hiding areas", f"{xai_result['info']['base_score']:.1%}")
                st.caption(f"The explanation checked {int(xai_result['info']['patches_checked'])} picture areas.")
            st.warning("This map explains which picture areas affected the model's score. It does not locate germs, prove decay, or show that food is safe or unsafe.")
        st.markdown("#### What the AI cannot see")
        st.write("FreshAI cannot see bacteria, chemical contamination or hidden damage inside the food. A picture is only a visual check. Please use normal food-safety practices and inspect the item yourself.")


with research_tab:
    st.markdown("## About the FreshAI research")
    st.markdown("FreshAI was built as a BioFusion project linking food science with computer vision and machine learning.")
    st.markdown("### What goes in and what comes out")
    step1, step2, step3 = st.columns(3)
    with step1:
        st.markdown("<div class='fa-step'><div class='fa-step-num'>1</div><strong>Input</strong><p class='fa-muted'>A photo of one fruit or vegetable.</p></div>", unsafe_allow_html=True)
    with step2:
        st.markdown("<div class='fa-step'><div class='fa-step-num'>2</div><strong>AI check</strong><p class='fa-muted'>One EfficientNet-B0 model compares the picture with learned examples.</p></div>", unsafe_allow_html=True)
    with step3:
        st.markdown("<div class='fa-step'><div class='fa-step-num'>3</div><strong>Output</strong><p class='fa-muted'>Food type, visible freshness stage, model scores and a hand-check reminder.</p></div>", unsafe_allow_html=True)

    st.markdown("### Research test results")
    st.markdown("<p class='fa-muted'>These are results from the project's held-out test set of 737 images. They describe that experiment, not a guarantee for every new photo.</p>", unsafe_allow_html=True)
    research_metrics = {
        "Joint accuracy": ("93.89%", "Correct produce + freshness matches"),
        "Freshness Macro-F1": ("94.01%", "Balance across the three freshness groups"),
        "Rotten recall": ("96.34%", "Share of Rotten test images found by the model"),
        "Joint test ECE": ("1.08%", "Average confidence gap across score groups"),
    }
    metric_cols = st.columns(4)
    for column, (label, (value, help_text)) in zip(metric_cols, research_metrics.items()):
        column.metric(label, value, help=help_text)

    with st.expander("What did the explanation research compare?"):
        st.write("Three explanation methods were tested on 32 selected validation images. The deletion and insertion comparison used six images per method, so these findings are exploratory.")
        xai_research_df = pd.DataFrame({
            "Method": ["Grad-CAM", "Integrated Gradients", "SmoothGrad"],
            "Deletion score (lower is better)": [0.2763, 0.3524, 0.3367],
            "Insertion score (higher is better)": [0.3927, 0.3571, 0.3629],
        }).set_index("Method")
        st.dataframe(xai_research_df, use_container_width=True)
        st.bar_chart(xai_research_df, height=260)
        st.caption("Grad-CAM had the strongest mean deletion/insertion results in this small experiment. The live app uses ONNX occlusion sensitivity to create an explanation for the current upload.")

    with st.expander("Model details and limits"):
        st.markdown(
            """
            - **Model:** one EfficientNet-B0, trained with transfer learning.
            - **Image input:** a 224 × 224 crop, RGB colour and ImageNet normalization.
            - **Food types:** Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple and Tomato.
            - **Visible freshness groups:** Fresh, Semi-Fresh and Rotten.
            - **Calibration:** scalar temperature scaling is applied to the model scores. Calibration was fitted on the validation set that was also used for checkpoint selection, so it is post-selection calibration.
            - **Not included:** microbial testing, food-safety certification or validated remaining shelf-life prediction.
            - **Inventory:** stored only in the current Streamlit session. It is not a permanent account or database.
            """
        )

    st.markdown("<div class='fa-disclaimer'>FreshAI is an educational research prototype. It supports visual screening and food-list organisation; it does not replace expert food inspection or food-safety guidance.</div>", unsafe_allow_html=True)


st.markdown(
    "<div class='fa-footer'>FreshAI · BioFusion · Food Science × AI<br>Made to make AI results easier to understand.</div>",
    unsafe_allow_html=True,
)
