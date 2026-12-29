
readme_content = r"""# FreshAI

**Food Freshness Screening & Inventory Assistant**

FreshAI is a BioFusion computer vision project combining Food Science and Machine Learning to classify the *visible freshness* of selected fruits and vegetables from a single photograph, explain which image regions influenced the prediction, and organize checked items in an exportable session inventory.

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

FreshAI accepts a single RGB photograph of a supported fruit or vegetable and classifies it into one of **24 joint classes** (8 produce types x 3 visible freshness stages).

| Supported Produce (8) | Visible Freshness Stages (3) |
| :--- | :--- |
| Banana, Bittermelon, Cucumber, Eggplant, Orange, Papaya, Pineapple, Tomato | **Fresh**, **Semi-Fresh**, **Rotten** |

### Core Capabilities
* **Joint Classification:** Predicts both produce identity and visible freshness stage in one forward pass.
* **Calibrated Probabilities:** Applies validation-fitted temperature scaling to raw model logits before aggregating marginal scores.
* **Live Visual Explanations:** Computes ONNX-compatible occlusion sensitivity heatmaps directly in the browser.
* **Manual Review Trigger:** Flags uncertain or potentially rotten items for human inspection using configured thresholds.
* **Session Inventory:** Logs checked produce, quantities, purchase dates, and storage notes with CSV export.

---

## 2. System Architecture

FreshAI uses a single **EfficientNet-B0** backbone exported to **ONNX** for low-latency CPU inference on Streamlit Community Cloud.

```mermaid
flowchart TD
    A[User Upload / Camera Input] --> B[Preprocessing<br/>RGB, Resize 256, CenterCrop 224, ImageNet Norm]
    B --> C[ONNX Runtime CPU]
    C --> D[EfficientNet-B0<br/>24 Output Logits]
    D --> E[Temperature Scaling<br/>T = 0.95376]
    E --> F[Marginal Aggregation<br/>8 Produce + 3 Stage Scores]
    F --> G[Dashboard Results & Score Bars]
    F --> H[Manual Inspection Policy]
    B --> I[Live Occlusion Sensitivity<br/>6x6 Patch Grid]
    C --> I
    I --> J[Explanation Heatmap Overlay]
```

| Component	Technology	Role
Frontend / UI	Streamlit	Upload, camera capture, metrics, XAI overlay, inventory
Backbone	EfficientNet-B0 (PyTorch)	24-class joint visual feature extraction & classification
Inference Engine	ONNX Runtime (CPU)	Portable deployment (freshlens.onnx, 15.4 MB)
Numerical Ops	NumPy, Pillow, Pandas	Image normalization, softmax calibration, CSV export
3. Model & Training Strategy

FreshAI applies transfer learning on EfficientNet-B0 initialized with ImageNet weights, trained in two stages on a Kaggle CUDA GPU.

Parameter	Configuration
Input Tensor	$3 \times 224 \times 224$ (RGB, ImageNet normalized)
Output Space	24 joint classes (Produce_Stage)
Loss Function	Class-weighted Cross-Entropy
Optimizer	AdamW
Stage 1 (Head Only)	Frozen backbone; up to 5 epochs
Stage 2 (Fine-Tuning)	Full model unfrozen with differential learning rates; up to 20 epochs
Selected Checkpoint	Epoch 16 (selected by validation joint Macro-F1)
4. Mathematical Formulations & Calibration
Temperature-Scaled Softmax

Given raw model logits $\mathbf{z} \in \mathbb{R}^{24}$ and a scalar temperature $T > 0$ fitted on the validation set, calibrated joint probabilities are computed as:

$$p_i = \frac{\exp(z_i / T)}{\sum_{j=1}^{24} \exp(z_j / T)}, \quad T = 0.95376$$
Marginal Score Aggregation

Produce probabilities $P(c)$ for $c \in \{1,\dots,8\}$ and freshness-stage probabilities $P(s)$ for $s \in \{\text{Fresh}, \text{Semi-Fresh}, \text{Rotten}\}$ are summed from the joint distribution:

$$P(c) = \sum_{i \in \mathcal{I}_c} p_i, \qquad P(s) = \sum_{i \in \mathcal{I}_s} p_i$$
Calibration & Scoring Metrics
Expected Calibration Error (ECE, $M = 15$ bins):
$$\text{ECE} = \sum_{m=1}^{M} \frac{\vert{}B_m\vert{}}{N} \left\vert{} \text{acc}(B_m) - \text{conf}(B_m) \right\vert{}$$
Multi-Class Brier Score:
$$\text{Brier} = \frac{1}{N} \sum_{n=1}^{N} \sum_{i=1}^{K} \left(p_{n,i} - y_{n,i}\right)^2$$
Negative Log-Likelihood (NLL):
$$\text{NLL} = -\frac{1}{N} \sum_{n=1}^{N} \log(p_{n, y_n})$$

Note: Temperature $T = 0.95376$ was fitted on the 710-image validation split previously used for checkpoint selection (post-selection calibration). The held-out test set was strictly excluded from calibration and threshold tuning.

5. Dataset & Preprocessing
Source: AgriFreshNET Freshness and Shelf-Life Dataset (Kaggle | Mendeley Data).
Data Hygiene: Of 14,160 raw files, 8,943 pre-augmented copies were excluded prior to splitting to prevent leakage. Another 416 images in label-conflict groups were quarantined.
Split	Images	Purpose
Training	3,354	Model fitting (online augmentation & class weights)
Validation	710	Checkpoint selection, temperature calibration & review thresholds
Test	737	One-time held-out evaluation
Total	4,801	Group-wise split (no source leakage across splits)

Deterministic Evaluation Transform: Convert to RGB -> Resize short side to 256 px -> Center crop $224 \times 224$ -> Normalize with ImageNet mean and standard deviation.

6. Held-Out Test Evaluation

Evaluated once on the held-out 737-image test set after checkpoint selection and validation-based calibration:

Metric	Test Result
Joint Accuracy (24 classes)	93.89%
Joint Balanced Accuracy	92.83%
Joint Macro-F1	92.68%
Produce Macro-F1 (8 classes)	99.67%
Freshness-Stage Accuracy (3 classes)	94.03%
Freshness-Stage Balanced Accuracy	94.00%
Freshness-Stage Macro-F1	94.01%
Rotten Recall	96.34%
Rotten Precision	96.73%
Rotten -> Fresh Critical Errors	1 / 246
Joint ECE (15 bins)	0.0108
Stage ECE (15 bins)	0.0111
Joint NLL	0.1579
Joint Brier Score	0.0895
7. Explainable AI (XAI)
A. Live Inference Explanation (Deployed App)

The Streamlit app runs gradient-free Occlusion Sensitivity over a $6 \times 6$ patch grid on the ONNX model, measuring the drop in target freshness probability when each patch is replaced with the ImageNet mean color.

B. Offline Research Comparison (Validation Samples)

Three post-hoc attribution methods were evaluated on 32 selected validation images (faithfulness curves computed on 6 images per method using a mean-color baseline):

Method	Deletion AUC (lower better)	Insertion AUC (higher better)
Grad-CAM	0.2763 +/- 0.0740	0.3927 +/- 0.0898
SmoothGrad	0.3367 +/- 0.0557	0.3629 +/- 0.1204
Integrated Gradients	0.3524 +/- 0.0993	0.3571 +/- 0.0758

Sanity & Stability Checks:

Grad-CAM similarity after $+5\%$ brightness shift: 0.9967
Trained vs. parameter-randomized Grad-CAM similarity: 0.0000
8. Manual Inspection Policy

To prevent overconfident predictions, FreshAI triggers a "Please check this item by hand" notice when either rule is met:

Rotten-stage probability $P(\text{Rotten}) \ge 0.039009$
Maximum freshness-stage probability $\max_s P(s) < 0.65$
Held-Out Test Outcome	Rate
All test items flagged for review	43.01%
Rotten test items flagged	100.00%
Non-Rotten test items flagged	14.46%
9. Repository Structure
Freshai/
Copy path
app.py
 Main Streamlit application
Copy path
requirements.txt
 Python dependencies
Copy path
README.md
 Project documentation
Copy path
model/
Copy path
freshlens.onnx
 Exported EfficientNet-B0 ONNX model
Copy path
labels.json
 Class map, normalization & calibration metadata
Copy path
research_results/
Copy path
test_metrics.json
 Held-out test evaluation metrics
Copy path
visualizations/
Copy path
VISUALIZATIONS.md
 Combined visual gallery
Copy path
eda/
 Dataset exploration plots
Copy path
preprocessing/
 Preprocessing checks
Copy path
training_validation/
 Loss/accuracy curves
Copy path
ece_metrics/
 Reliability bins, CSV reports & confusion matrices
Copy path
gradcam_xai/
 Grad-CAM, IG & SmoothGrad outputs
Copy path
samples/
Copy path
SAMPLES.md
 Sample predictions & visual previews
Copy path
10. Local Setup & Deployment
Run Locally
git clone [https://github.com/Erenjudas/Freshai.git](https://github.com/Erenjudas/Freshai.git)
cd Freshai
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
Deploy on Streamlit Community Cloud
Open share.streamlit.io and sign in with GitHub.
Select repository Erenjudas/Freshai, branch main, and main file app.py.
Click Deploy.
11. Limitations & Future Work
Surface Appearance Only: Cannot detect internal rot, pathogens, or chemical contamination.
Domain Shift: Real-world phone cameras, lighting, and backgrounds may differ from training imagery.
Post-Selection Calibration: An independent calibration set is recommended for future releases.
No Validated Shelf-Life Regression: Folder day ranges are not used as ground-truth expiry labels.
Session-Only Inventory: Adding a persistent database and user authentication is planned as future work.
12. Acknowledgement

This project uses the AgriFreshNET Freshness and Shelf-Life image dataset. Original dataset authors retain full credit; please refer to the Mendeley Data and Kaggle pages for licensing and citation details.

FreshAI - BioFusion - Food Science x Computer Vision x Machine Learning
"""

from pathlib import Path
Path("/tmp/freshai_push").mkdir(parents=True, exist_ok=True)
out = Path("/tmp/freshai_push/README.md")
out.write_text(readme_content.strip() + "\n", encoding="utf-8")
print(f"README.md saved cleanly at {out} ({out.stat().st_size} bytes)")
