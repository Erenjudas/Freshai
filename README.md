# FreshAI
... (yahan upar wala poora README paste karo) ...

# FreshAI

**Food Freshness Screening & Inventory Assistant**

FreshAI is a BioFusion computer vision project that combines Food Science and Machine Learning to classify the *visible freshness* of selected fruits and vegetables from a single photograph, explain which image regions influenced the prediction, and organize checked items in an exportable session inventory.

> **Research Notice:** FreshAI is an academic research prototype that evaluates visible surface appearance only. It does not detect bacteria, toxins, pesticide residues, or internal spoilage, and it does not certify food safety or predict validated remaining shelf life.

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Model & Training Strategy](#3-model--training-strategy)
4. [Mathematical Formulations & Calibration](#4-mathematical-formulations--calibration)
5. [Dataset & Preprocessing](#5-dataset--preprocessing)
6. [Held-Out Test Evaluation](#6-held-out-test-evaluation)
7. [Explainable AI (XAI)](#7-explainable-ai-xai)
8. [Manual Inspection Policy](#8-manual-inspection-policy)
9. [Repository Structure](#9-repository-structure)
10. [Local Setup & Deployment](#10-local-setup--deployment)
11. [Limitations & Future Work](#11-limitations--future-work)
12. [Acknowledgement](#12-acknowledgement)

---

## 1. Overview

FreshAI takes one RGB photograph of a supported fruit or vegetable and classifies it into one of **24 joint classes** (8 produce types × 3 freshness stages).

| Supported Produce | Visible Freshness Stages |
| :--- | :--- |
| Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato | **Fresh**, **Semi-Fresh**, **Rotten** |

### Core Capabilities
* **Joint Classification:** Predicts both produce identity and visible freshness stage in a single forward pass.
* **Calibrated Probabilities:** Applies validation-fitted temperature scaling to raw model logits before aggregating marginal scores.
* **Live Visual Explanations:** Computes ONNX-compatible occlusion sensitivity maps directly in the browser.
* **Manual Review Trigger:** Flags uncertain or potentially spoiled items for human inspection based on configured thresholds.
* **Session Inventory:** Logs checked produce, quantities, purchase dates, and storage notes with one-click CSV export.

---

## 2. System Architecture

FreshAI relies on a single EfficientNet-B0 backbone exported to ONNX for low-latency CPU inference on Streamlit Community Cloud.

```mermaid
flowchart TD
    A[User Upload / Camera Input] --> B[Preprocessing<br/>RGB, Resize 256, CenterCrop 224, ImageNet Norm]
    B --> C[ONNX Runtime CPU]
    C --> D[EfficientNet-B0<br/>24 Output Logits]
    D --> E[Temperature Scaling<br/>T = 0.95376]
    E --> F[Marginal Aggregation<br/>8 Produce Scores + 3 Stage Scores]
    F --> G[Dashboard Results & Score Bars]
    F --> H[Manual Inspection Policy]
    B --> I[Live Occlusion Sensitivity]
    C --> I
    I --> J[Explanation Heatmap Overlay]
