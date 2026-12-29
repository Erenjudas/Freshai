from __future__ import annotations

# FreshAI — visual food-freshness screening and inventory assistant.
# Runtime assets: model/freshai.onnx (or model/freshlens.onnx) and model/labels.json.
# Optional research asset: research_results/test_metrics.json.
# Run with: streamlit run app.py
# Live explanations use ONNX occlusion sensitivity. Offline XAI research results
# (Grad-CAM, Integrated Gradients and SmoothGrad) are presented separately.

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
    page_title="FreshAI | Food Freshness Screening",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

THEME = {
    "background": "#F9FAFB",
    "white": "#FFFFFF",
    "border": "#E5E7EB",
    "green": "#0F766E",
    "green_dark": "#115E59",
    "green_soft": "#ECFDF5",
    "coral": "#E11D48",
    "coral_soft": "#FEF2F2",
    "gold": "#D97706",
    "gold_soft": "#FFFBEB",
    "ink": "#111827",
    "muted": "#64748B",
    "soft": "#F3F4F6",
}

st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@500;600&display=swap');
      :root {{
        --fa-bg: {THEME['background']};
        --fa-white: {THEME['white']};
        --fa-border: {THEME['border']};
        --fa-accent: {THEME['green']};
        --fa-accent-dark: {THEME['green_dark']};
        --fa-ink: {THEME['ink']};
        --fa-muted: {THEME['muted']};
        --fa-soft: {THEME['soft']};
      }}
      html, body, [class*="css"], [data-testid="stAppViewContainer"] {{
        font-family: 'IBM Plex Sans', sans-serif;
        color: var(--fa-ink);
        font-variant-numeric: tabular-nums;
      }}
      .stApp {{ background: var(--fa-bg); }}
      [data-testid="stHeader"] {{ background: rgba(249,250,251,.96); }}
      [data-testid="stToolbar"] {{ right: 1rem; }}
      #MainMenu, footer, [data-testid="stDeployButton"] {{ display: none !important; }}
      [data-testid="stSidebar"] {{ background: var(--fa-white); border-right: 1px solid var(--fa-border); }}
      .block-container {{ max-width: 1240px; padding-top: 1.25rem !important; padding-bottom: 2.5rem; }}
      h1, h2, h3, h4 {{
        color: var(--fa-ink);
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -.03em !important;
      }}
      h1 {{ font-size: clamp(1.9rem, 3.2vw, 2.65rem) !important; }}
      h2 {{ font-size: clamp(1.45rem, 2.4vw, 1.9rem) !important; }}
      h3 {{ font-size: 1.1rem !important; }}
      p, li, label, .stMarkdown {{ color: var(--fa-ink); }}
      small, [data-testid="stCaptionContainer"] {{ color: var(--fa-muted) !important; }}

      /* Top navigation and compact product hero */
      .fa-topbar {{
        display:flex; align-items:center; justify-content:space-between; gap:1rem;
        padding:.15rem 0 .9rem; margin:0 0 .35rem;
        border-bottom:1px solid var(--fa-border);
      }}
      .fa-brand {{ display:flex; align-items:center; gap:.72rem; min-width:0; }}
      .fa-wordmark {{
        color:var(--fa-ink); font-family:'IBM Plex Serif',serif;
        font-size:1.55rem; font-weight:600; letter-spacing:-.045em;
        line-height:1; white-space:nowrap;
      }}
      .fa-brand-tag {{
        display:inline-flex; align-items:center; padding:.25rem .52rem;
        border:1px solid #99F6E4; border-radius:999px;
        background:#F0FDFA; color:#115E59; font-size:.65rem;
        font-weight:700; letter-spacing:.09em; text-transform:uppercase;
      }}
      .fa-top-meta {{ color:var(--fa-muted); font-size:.76rem; font-weight:500; text-align:right; }}
      .fa-hero {{
        background:var(--fa-white); border:1px solid var(--fa-border);
        border-radius:12px; padding:1.15rem 1.3rem; margin:.85rem 0 1.1rem;
      }}
      .fa-eyebrow {{ color:var(--fa-accent); font-size:.68rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }}
      .fa-title {{
        color:var(--fa-ink); font-family:'IBM Plex Sans',sans-serif;
        font-size:clamp(1.55rem,3vw,2.25rem); line-height:1.12;
        letter-spacing:-.04em; font-weight:700; margin:.35rem 0 .35rem;
      }}
      .fa-title span {{ color:var(--fa-accent); }}
      .fa-subtitle {{ color:var(--fa-muted); font-size:.93rem; max-width:820px; line-height:1.55; margin:0; }}
      .fa-feature-row {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.65rem; margin-top:.9rem; }}
      .fa-feature {{ border:1px solid var(--fa-border); border-radius:10px; padding:.65rem .75rem; background:#FFFFFF; }}
      .fa-feature strong {{ display:block; font-size:.82rem; font-weight:600; margin-bottom:.12rem; }}
      .fa-feature span {{ display:block; color:var(--fa-muted); font-size:.74rem; line-height:1.4; }}

      /* Native Streamlit tabs styled as a segmented SaaS navigation */
      [data-testid="stTabs"] > div:first-child {{ border-bottom:1px solid var(--fa-border); gap:.2rem; }}
      [data-testid="stTabs"] button[role="tab"] {{
        color:#64748B; font-family:'IBM Plex Sans',sans-serif; font-size:.88rem;
        font-weight:600; padding:.62rem 1rem; border-radius:8px 8px 0 0;
      }}
      [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{ color:var(--fa-accent) !important; }}
      [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ height:2px; background:var(--fa-accent) !important; }}
      [data-testid="stTabs"] [data-baseweb="tab-border"] {{ background:transparent; }}

      /* Cards, status labels and metrics */
      .fa-card {{ background:#FFFFFF; border:1px solid var(--fa-border); border-radius:12px; padding:1rem 1.05rem; }}
      .fa-card-title {{ color:var(--fa-ink); font-weight:600; font-size:.98rem; margin-bottom:.3rem; }}
      .fa-muted {{ color:var(--fa-muted); font-size:.86rem; line-height:1.55; }}
      .fa-mono {{ font-family:'IBM Plex Mono',monospace; font-variant-numeric:tabular-nums; }}
      .fa-stage {{ display:inline-block; border-radius:999px; padding:.34rem .7rem; font-weight:600; font-size:.78rem; border:1px solid; }}
      .fa-fresh {{ color:#065F46; background:#ECFDF5; border-color:#A7F3D0; }}
      .fa-semi {{ color:#92400E; background:#FFFBEB; border-color:#FDE68A; }}
      .fa-rotten {{ color:#991B1B; background:#FEF2F2; border-color:#FECACA; }}
      .fa-review {{ background:#FFFBEB; border:1px solid #FDE68A; border-radius:10px; padding:.85rem .95rem; color:#92400E; }}
      .fa-success {{ background:#ECFDF5; border:1px solid #A7F3D0; border-radius:10px; padding:.85rem .95rem; color:#065F46; }}
      .fa-step {{ background:#FFFFFF; border:1px solid var(--fa-border); border-radius:10px; padding:.9rem; height:100%; }}
      .fa-step-num {{ display:inline-grid; place-items:center; min-width:30px; height:26px; padding:0 .3rem; border:1px solid #99F6E4; border-radius:6px; background:#F0FDFA; color:#0F766E; font-family:'IBM Plex Mono',monospace; font-size:.75rem; font-weight:600; margin-bottom:.55rem; }}
      .fa-small-label {{ color:var(--fa-muted); font-size:.7rem; text-transform:uppercase; letter-spacing:.08em; font-weight:600; }}
      .fa-disclaimer {{ color:var(--fa-muted); font-size:.75rem; line-height:1.55; border-top:1px solid var(--fa-border); padding-top:.8rem; margin-top:1rem; }}
      .fa-bar-row {{ margin:.58rem 0 .72rem; }}
      .fa-bar-head {{ display:flex; justify-content:space-between; gap:1rem; font-size:.86rem; margin-bottom:.3rem; }}
      .fa-bar-track {{ height:8px; width:100%; background:#E5E7EB; border-radius:999px; overflow:hidden; }}
      .fa-bar-fill {{ height:8px; border-radius:999px; }}
      .fa-arch-node {{ flex:1 1 130px; background:#FFFFFF; border:1px solid var(--fa-border); border-radius:10px; padding:.8rem; text-align:center; min-width:120px; }}
      .fa-arch-node strong {{ display:block; font-size:.83rem; font-weight:600; margin-bottom:.25rem; }}
      .fa-arch-node span {{ color:var(--fa-muted); font-size:.73rem; line-height:1.4; }}
      .fa-arch-arrow {{ color:#94A3B8; font-size:1rem; font-weight:500; align-self:center; padding:0 .1rem; }}
      .fa-footer {{ color:var(--fa-muted); font-size:.75rem; text-align:center; padding:1.1rem 0 .2rem; margin-top:1.2rem; border-top:1px solid var(--fa-border); }}

      /* Inputs and data components */
      [data-testid="stFileUploader"] section {{ background:#FFFFFF; border:1px dashed #CBD5E1; border-radius:10px; }}
      [data-testid="stCameraInput"] {{ border-radius:10px; overflow:hidden; }}
      .stButton > button, .stDownloadButton > button {{
        min-height:2.55rem; border:1px solid #D1D5DB; border-radius:9px;
        background:#FFFFFF; color:#111827; font-family:'IBM Plex Sans',sans-serif;
        font-size:.88rem; font-weight:600; transition:background .15s ease,border-color .15s ease;
      }}
      .stButton > button:hover, .stDownloadButton > button:hover {{ border-color:#0F766E; color:#0F766E; background:#F8FAFC; }}
      .stButton > button[kind="primary"] {{ background:#0F766E; border-color:#0F766E; color:#FFFFFF; }}
      .stButton > button[kind="primary"]:hover {{ background:#115E59; border-color:#115E59; color:#FFFFFF; }}
      .stMetric {{ background:#FFFFFF; border:1px solid var(--fa-border); border-radius:10px; padding:12px 14px; }}
      [data-testid="stMetricLabel"] {{ color:var(--fa-muted); font-size:.78rem; }}
      [data-testid="stMetricValue"] {{ color:var(--fa-ink); font-family:'IBM Plex Mono',monospace !important; font-variant-numeric:tabular-nums; font-size:1.42rem; }}
      [data-testid="stDataFrame"] {{ border:1px solid var(--fa-border); border-radius:10px; overflow:hidden; }}
      div[data-testid="stExpander"] {{ background:#FFFFFF; border:1px solid var(--fa-border); border-radius:10px; }}
      [data-baseweb="select"] > div, [data-testid="stNumberInput"] input, [data-testid="stDateInput"] input {{ border-radius:8px; }}
      hr {{ border-color:var(--fa-border); }}
      @media (max-width:760px) {{
        .block-container {{ padding-left:1rem; padding-right:1rem; }}
        .fa-topbar {{ align-items:flex-start; }}
        .fa-top-meta {{ max-width:125px; font-size:.68rem; }}
        .fa-feature-row {{ grid-template-columns:1fr; }}
        [data-testid="stTabs"] button[role="tab"] {{ padding:.55rem .55rem; font-size:.77rem; }}
      }}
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
        return "The photo looks most like the Fresh examples used to train FreshAI. Keep following normal storage guidance and check the item again later."
    if stage == "Semi-Fresh":
        return "The photo looks most like the Semi-Fresh examples. Check it closely and consider using it sooner if it appears suitable."
    return "The photo looks most like the Rotten examples used in training. Check the item carefully and follow trusted food-handling guidance. This photo result cannot decide whether food is safe."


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
# 5. TOP NAVIGATION + COMPACT HERO
# -----------------------------------------------------------------------------
st.markdown(
    """
    <header class="fa-topbar">
      <div class="fa-brand">
        <div class="fa-wordmark">FreshAI</div>
        <span class="fa-brand-tag">BioFusion</span>
      </div>
      <div class="fa-top-meta">Food science and artificial intelligence<br>Visual freshness screening</div>
    </header>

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
    "Scan",
    "Inventory",
    "Explainability",
    "How It Works",
])

with scan_tab:
    st.markdown(
        """
        <section class="fa-hero">
          <div class="fa-eyebrow">FOOD SCIENCE · COMPUTER VISION</div>
          <div class="fa-title">Understand visible freshness. <span>Make informed choices.</span></div>
          <p class="fa-subtitle">Upload one clear photo of a supported fruit or vegetable. FreshAI estimates its visible freshness group, explains which image areas influenced the score and helps organise checked items.</p>
          <div class="fa-feature-row">
            <div class="fa-feature"><strong>Photo-based screening</strong><span>Checks eight supported fruit and vegetable types.</span></div>
            <div class="fa-feature"><strong>Clear prediction scores</strong><span>Shows Fresh, Semi-Fresh and Rotten probabilities.</span></div>
            <div class="fa-feature"><strong>Explainable result</strong><span>Shows image areas that changed the model score.</span></div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("## Scan a fruit or vegetable")
    st.markdown("<p class='fa-muted'>Place one item in good light and take a clear photo. This helps the AI compare its visible appearance.</p>", unsafe_allow_html=True)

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
            "Analyze photo",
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
                    reasons.append("The Rotten-stage score reached the manual-check line.")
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
            m1.metric("Model score", f"{result['stage_confidence']:.1%}")
            m2.metric("Rotten-stage score", f"{result['rotten_probability']:.1%}")
            st.markdown("#### How the AI scored each freshness stage")
            probability_bars(result["stage_probabilities"], kind="stage")
            st.caption("These are model scores. They are not a food-safety test or a guarantee.")
            with st.expander("See which food type scores were considered"):
                probability_bars(result["produce_probabilities"], kind="produce")
            with st.expander("What do these scores mean?"):
                st.write("FreshAI gives each possible answer a score. The highest score becomes the displayed result. A high score does not prove that the prediction is correct. The system asks for a hand check when its configured review rules are triggered.")


with inventory_tab:
    st.markdown("## Inventory")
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
    st.markdown("## Explainability")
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
            st.warning("This map shows which picture areas changed the model score when hidden. It cannot locate germs, prove decay or tell whether food is safe.")
        st.markdown("#### What the AI cannot see")
        st.write("FreshAI cannot see bacteria, chemical contamination or hidden damage inside the food. A picture is only a visual check. Please use normal food-safety practices and inspect the item yourself.")


with research_tab:
    st.markdown("## How FreshAI works")
    st.markdown(
        "<p class='fa-muted'>FreshAI is a BioFusion research prototype. It combines food-related questions with computer vision so that both everyday users and technical reviewers can understand what happens.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("### In everyday words")
    plain_cols = st.columns(4, gap="medium")
    plain_steps = [
        ("01", "Upload", "Choose one clear photo of a supported fruit or vegetable."),
        ("02", "Preprocess", "The photo is resized, centred and prepared in the same way as training images."),
        ("03", "EfficientNet-B0 ONNX", "One trained image model scores the food type and visible freshness group."),
        ("04", "Calibrated output and XAI", "FreshAI shows the scores, a hand-check prompt and an optional image explanation."),
    ]
    for col, (num, title, detail) in zip(plain_cols, plain_steps):
        with col:
            st.markdown(
                f"<div class='fa-step'><div class='fa-step-num'>{num}</div><strong>{title}</strong><p class='fa-muted'>{detail}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown("### Technical model architecture")
    st.markdown(
        "<p class='fa-muted'>One EfficientNet-B0 model performs the image classification. The app then groups its 24 joint class scores into produce and freshness scores.</p>",
        unsafe_allow_html=True,
    )
    arch_html = """
    <div style="display:flex;flex-wrap:wrap;align-items:stretch;gap:.45rem;margin:.8rem 0 1rem;">
      <div class="fa-arch-node"><strong>Photo input</strong><span>RGB image</span></div><div class="fa-arch-arrow">→</div>
      <div class="fa-arch-node"><strong>Preprocessing</strong><span>Resize, centre crop to 224 × 224, ImageNet normalization</span></div><div class="fa-arch-arrow">→</div>
      <div class="fa-arch-node"><strong>EfficientNet-B0</strong><span>Single ImageNet-pretrained CNN, exported to ONNX</span></div><div class="fa-arch-arrow">→</div>
      <div class="fa-arch-node"><strong>24 class scores</strong><span>8 produce types × 3 visible freshness stages</span></div><div class="fa-arch-arrow">→</div>
      <div class="fa-arch-node"><strong>Post-processing</strong><span>Temperature scaling and probability aggregation</span></div><div class="fa-arch-arrow">→</div>
      <div class="fa-arch-node"><strong>User result</strong><span>Food type, freshness scores and hand-check prompt</span></div>
    </div>
    """
    st.markdown(arch_html, unsafe_allow_html=True)

    with st.expander("What happens inside the model?", expanded=False):
        st.markdown(
            """
            **Training and inference flow**

            1. The dataset was cleaned and reviewed before model training. Filename-identified augmented copies were excluded from the original-image split, and conflicting label groups were quarantined.
            2. Images were resized and cropped to 224 × 224 pixels, converted to RGB and normalized using ImageNet channel statistics.
            3. EfficientNet-B0 started with ImageNet-pretrained weights. Training first froze the feature backbone and trained the classification head, then fine-tuned the full network with smaller learning rates.
            4. The output layer has 24 joint classes: each supported produce type paired with Fresh, Semi-Fresh or Rotten.
            5. The app applies the temperature stored in `labels.json`, then sums joint probabilities to create eight produce scores and three freshness-stage scores.
            6. An inspection rule flags low top-stage confidence or a Rotten probability that reaches the configured threshold. The purchase date, storage choice and quantity entered in the app are currently used for inventory organisation only; they are **not** model inputs and do not change the image prediction.
            """
        )

    st.markdown("### What goes in and what comes out")
    io_left, io_right = st.columns(2, gap="large")
    with io_left:
        st.markdown(
            """
            <div class="fa-card">
              <div class="fa-card-title">Input to the AI</div>
              <ul>
                <li>One photo of a fruit or vegetable.</li>
                <li>RGB image, prepared as a 224 × 224 crop.</li>
                <li>Image pixels are the only prediction input.</li>
              </ul>
              <p class="fa-muted">Purchase date, storage place and quantity are optional inventory details, not model features.</p>
            </div>
            """, unsafe_allow_html=True
        )
    with io_right:
        st.markdown(
            """
            <div class="fa-card">
              <div class="fa-card-title">Output from the AI</div>
              <ul>
                <li>One of 8 supported produce labels.</li>
                <li>One visible stage: Fresh, Semi-Fresh or Rotten.</li>
                <li>Model scores for the possible labels.</li>
                <li>A manual-check prompt when review rules trigger.</li>
              </ul>
              <p class="fa-muted">It does not output a laboratory result, safety certificate or validated expiry date.</p>
            </div>
            """, unsafe_allow_html=True
        )

    st.markdown("### Research test results")
    st.markdown(
        "<p class='fa-muted'>These are results from the held-out test set of 737 images. They describe this dataset experiment and do not guarantee the same performance on every phone photo or in every shop.</p>",
        unsafe_allow_html=True,
    )
    research_metrics = [
        ("Joint accuracy", "93.89%", "Correct food type + freshness matches"),
        ("Joint Macro-F1", "92.68%", "Average F1 across 24 joint classes"),
        ("Freshness Macro-F1", "94.01%", "Performance across 3 freshness stages"),
        ("Rotten recall", "96.34%", "Share of Rotten test images found"),
        ("Rotten precision", "96.73%", "Share of Rotten predictions that were correct"),
        ("Joint test ECE", "1.08%", "Confidence-to-accuracy gap across score groups"),
    ]
    metric_cols = st.columns(3)
    for idx, (label, value, help_text) in enumerate(research_metrics):
        metric_cols[idx % 3].metric(label, value, help=help_text)

    st.markdown("### Explainable AI research")
    st.markdown(
        "<p class='fa-muted'>The research compared three ways to highlight image regions that influenced predictions. The comparison below used six selected validation images per method; treat it as exploratory.</p>",
        unsafe_allow_html=True,
    )
    xai_research_df = pd.DataFrame(
        {
            "Method": ["Grad-CAM", "Integrated Gradients", "SmoothGrad"],
            "Deletion AUC (lower is better)": [0.2763, 0.3524, 0.3367],
            "Insertion AUC (higher is better)": [0.3927, 0.3571, 0.3629],
        }
    ).set_index("Method")
    st.dataframe(xai_research_df.style.format("{:.4f}"), use_container_width=True)
    st.bar_chart(xai_research_df, height=260)
    st.caption(
        "Grad-CAM had the strongest average deletion/insertion results in this small experiment. "
        "The live app uses ONNX occlusion sensitivity for the current photo; it is a different explanation method."
    )

    st.markdown("### What FreshAI cannot do yet")
    limits_left, limits_right = st.columns(2, gap="large")
    with limits_left:
        st.markdown(
            """
            <div class="fa-card">
              <div class="fa-card-title">Food and biology limits</div>
              <ul>
                <li><strong>No food-safety test:</strong> a photo cannot detect bacteria, viruses, toxins or chemical contamination.</li>
                <li><strong>No internal inspection:</strong> the model cannot see hidden damage, internal rot, smell, taste or texture.</li>
                <li><strong>No shelf-life prediction:</strong> it does not calculate a scientifically validated number of days remaining.</li>
                <li><strong>Visible appearance only:</strong> a Fresh result does not mean the food is safe to eat.</li>
              </ul>
            </div>
            """, unsafe_allow_html=True
        )
    with limits_right:
        st.markdown(
            """
            <div class="fa-card">
              <div class="fa-card-title">Model and product limits</div>
              <ul>
                <li><strong>Supported foods only:</strong> Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple and Tomato.</li>
                <li><strong>Photo sensitivity:</strong> lighting, blur, angle, background and camera quality can affect predictions.</li>
                <li><strong>Calibration caveat:</strong> temperature scaling used validation data that had already been used for checkpoint selection; this is post-selection calibration.</li>
                <li><strong>Inventory storage:</strong> the food list is held in the current app session and is not a permanent account or database.</li>
                <li><strong>Explanation limits:</strong> heatmaps show model sensitivity, not the biological cause of deterioration.</li>
              </ul>
            </div>
            """, unsafe_allow_html=True
        )

    with st.expander("Dataset and experiment details"):
        st.markdown(
            """
            - **Dataset used:** AgriFreshNET-based FreshAI working dataset.
            - **Original usable images:** 4,801 after the EDA exclusions and group-wise split.
            - **Splits:** 3,354 training, 710 validation and 737 held-out test images.
            - **Leakage control:** source groups were kept within one split; pre-augmented filename variants were excluded and augmentation was applied during training.
            - **Model:** one EfficientNet-B0 with 24 joint output classes.
            - **Training:** two-stage transfer learning: frozen feature backbone followed by full fine-tuning.
            - **Evaluation caution:** the test set was reserved for final evaluation and was not used to select the checkpoint or tune the Rotten inspection threshold.
            - **XAI scope:** 32 selected validation images were explained; faithfulness comparison used six images per method. Brightness stability was evaluated using a +5% brightness change.
            """
        )

    st.markdown(
        "<div class='fa-disclaimer'>FreshAI is an educational BioFusion research prototype for visible-freshness screening and food-list organisation. It does not replace food-science assessment, food-safety guidance or laboratory testing.</div>",
        unsafe_allow_html=True,
    )


st.markdown(
    "<div class='fa-footer'>FreshAI · BioFusion · Food Science + AI<br>Clear results for everyday users. Transparent methods for technical reviewers.</div>",
    unsafe_allow_html=True,
)
