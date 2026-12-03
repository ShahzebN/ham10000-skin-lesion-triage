# HAM10000 Skin-Lesion Triage (`ResNet-18`)

Leakage-safe, uncertainty-aware skin-lesion triage on **HAM10000** using a CPU-ready **ResNet-18** (`resnet18_ham10000.pt`, ~42.73 MB) trained with **tempered inverse-frequency class weighting ($p = 0.5$)**, **confidence-based selective deferral ($\tau = 0.65$)**, **Grad-CAM** visual explanations, and a **Streamlit** prototype.

---

## Overview

Dermoscopic triage on HAM10000 (`10,015` images across `7,470` unique physical lesions, including `1,956` multi-image lesions) faces severe class imbalance toward benign nevi (`nv`), higher clinical risk when high-concern lesions (`mel`, `bcc`, `akiec`) are missed, lighting/contrast shifts, and patient-lesion data leakage risks.

This pipeline addresses these challenges through:
* **Leak-Free Splitting (`lesion_id`):** Train, validation, and test splits (`1,513` held-out test images) are grouped strictly by `lesion_id` so multiple photographs of the same lesion never cross splits.
* **Tempered Class Weighting ($p = 0.5$):** Uses $w_c = \left(\frac{N}{K \cdot n_c}\right)^{0.5}$ in Cross-Entropy Loss to protect minority and high-concern classes without destabilizing optimization or probability calibration.
* **Selective Triage & Deferral ($\tau = 0.65$):** Routes uncertain predictions ($\max_c P(y=c \mid x) < 0.65$) and confident high-concern predictions (`mel`, `bcc`, `akiec`) to dermatologist review.
* **Explainability & CPU Deployment:** Pairs strict `224 × 224` ImageNet channel normalization with **Grad-CAM** heatmaps inside a lightweight CPU-compatible Streamlit app.

---

## Dataset & Preprocessing

* **Dataset:** HAM10000 (`10,015` dermoscopy images across `7` diagnostic categories: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
* **Grouping:** Grouped by `lesion_id` (`7,470` unique lesions; `5,514` single-image and `1,956` multi-image lesions) prior to splitting.
* **Image Transforms:**
  * Resized to `224 × 224` RGB.
  * Random spatial augmentations applied **exclusively on the training split**.
  * Strict ImageNet channel normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) enforced identically across training, validation, testing, stress testing, and Streamlit inference.

---

## Key Results (Held-Out Test Set: `1,513` Images)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Overall Test Accuracy** | `79.84%` | Full test set (no deferral) |
| **Macro-F1** | `0.6122` | Unweighted mean across all 7 lesion classes |
| **Balanced Accuracy** | `63.03%` | Mean per-class recall across all 7 classes |
| **Expected Calibration Error (ECE)** | `0.0368` | Meets `< 0.05` calibration target without post-hoc scaling |
| **Uncertain Deferrals ($\text{conf} < 0.65$)** | `20.22%` | Routed due to low top-class softmax probability |
| **Confident High-Concern Referrals** | `10.65%` | Confident predictions in `{mel, bcc, akiec}` referred |
| **Total Specialist Referrals ($\tau = 0.65$)** | `30.87%` | Combined uncertain (`20.22%`) + high-concern (`10.65%`) |
| **Kept-Set Accuracy ($\tau = 0.65$)** | `88.07%` | `+8.23` percentage points over full-set baseline |
| **High-Concern Sensitivity ($\tau = 0.65$)** | `78.80%` | Protection on `{mel, bcc, akiec}` with referral |
| **Lighting/Contrast Stress Shift** | `73.4%` Acc / `0.062` ECE | Evaluated under brightness and contrast perturbations |
| **Checkpoint Footprint** | `~42.73 MB` | `resnet18_ham10000.pt` (CPU-ready inference) |

---

## Repository Structure

```text
ham10000-skin-lesion-triage/
├── app.py                  # Streamlit CPU triage interface with Grad-CAM overlays
├── train.py                # lesion_id-grouped split & tempered weighting (p = 0.5)
├── evaluate.py             # Test metrics, confusion matrix, and ECE calibration
├── deferral.py             # Selective deferral (tau = 0.65) & stress-test evaluation
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT License
└── README.md               # Project documentation
