import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# ==============================================================================
# Page Configuration & Styling
# ==============================================================================
st.set_page_config(
    page_title="Skin-Lesion Triage System | AI4003 CEP",
    page_icon="🔬",
    layout="wide",
)

# ==============================================================================
# Locked Model Constants (Must match Task D/E/F: resnet18_ham10000.pt)
# ==============================================================================
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_FULL_NAMES = {
    "akiec": "Actinic Keratoses / Bowen's Disease (akiec)",
    "bcc": "Basal Cell Carcinoma (bcc)",
    "bkl": "Benign Keratosis-like Lesions (bkl)",
    "df": "Dermatofibroma (df)",
    "mel": "Melanoma (mel)",
    "nv": "Melanocytic Nevi (nv)",
    "vasc": "Vascular Lesions (vasc)",
}
HIGH_CONCERN_CLASSES = {"akiec", "bcc", "mel"}

LOCALIZATION_OPTIONS = [
    "Leave blank / Unknown",
    "abdomen",
    "acral",
    "back",
    "chest",
    "ear",
    "face",
    "foot",
    "genital",
    "hand",
    "lower extremity",
    "neck",
    "scalp",
    "trunk",
    "upper extremity",
]

# Default validation-tuned threshold from Task E (reports/task_e_simple.txt)
DEFAULT_CONF_THRESHOLD = 0.65

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
LOCKED_MODEL_PATH = PROJECT_ROOT / "models" / "resnet18_ham10000.pt"

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ==============================================================================
# Model Loading (CPU-Only as per Requirement R5 & G.iii)
# ==============================================================================
@st.cache_resource
def load_locked_model(model_path: Path):
    """Loads the final locked ResNet-18 checkpoint strictly on CPU."""
    if not model_path.exists():
        raise FileNotFoundError(f"Locked model checkpoint not found at: {model_path}")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    state_dict = torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
    model.load_state_dict(state_dict)
    model.to(torch.device("cpu"))
    model.eval()

    size_mb = model_path.stat().st_size / (1024 * 1024)
    return model, size_mb


# ==============================================================================
# Real Grad-CAM Explanation on ResNet-18 layer4
# ==============================================================================
def compute_gradcam(model: nn.Module, input_tensor: torch.Tensor, target_class_idx: int) -> np.ndarray:
    """
    Computes Grad-CAM saliency map for the target class using ResNet-18's final conv block (layer4).
    """
    activations = []
    gradients = []

    def forward_hook(_module, _inp, out):
        activations.append(out.detach())

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    target_layer = model.layer4[-1]
    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad()
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = model(x)
        score = logits[0, target_class_idx]
        score.backward()

        act = activations[0][0]      # (C, H, W)
        grad = gradients[0][0]       # (C, H, W)
        weights = grad.mean(dim=(1, 2))  # Global average pooling over spatial dims

        cam = torch.zeros(act.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * act[i]

        cam = F.relu(cam)
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.numpy()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


def create_heatmap_overlay(pil_image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlays a jet-style Grad-CAM heatmap onto the original image without needing OpenCV."""
    import matplotlib

    resized_img = pil_image.resize((224, 224))
    img_arr = np.array(resized_img, dtype=np.float32) / 255.0

    # Resize CAM (7x7) -> (224x224) using PIL bilinear interpolation
    cam_uint8 = np.uint8(np.clip(cam, 0.0, 1.0) * 255)
    cam_resized = np.array(Image.fromarray(cam_uint8).resize((224, 224), resample=Image.BILINEAR), dtype=np.float32) / 255.0

    colormap = matplotlib.colormaps["jet"]
    heatmap_rgb = colormap(cam_resized)[:, :, :3]  # Drop alpha channel

    blended = (1.0 - alpha) * img_arr + alpha * heatmap_rgb
    blended_uint8 = np.uint8(np.clip(blended, 0.0, 1.0) * 255)
    return Image.fromarray(blended_uint8)


# ==============================================================================
# Safe Image Validation (Requirement G.iii)
# ==============================================================================
def validate_and_load_image(uploaded_file) -> tuple[Image.Image | None, str | None]:
    """Safely validates uploaded bytes as a readable RGB image without crashing."""
    try:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes:
            return None, "The uploaded file is empty (0 bytes)."
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()  # Verify file header & integrity
        # Re-open after verify() before converting
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if img.width < 16 or img.height < 16:
            return None, f"Image dimensions ({img.width}x{img.height}) are too small for dermoscopic analysis."
        return img, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Invalid or corrupted image file ({type(exc).__name__}). Please upload a valid JPG or PNG skin-lesion image."
    except Exception as exc:
        return None, f"Unexpected error reading file: {exc}"


# ==============================================================================
# Triage Decision Rule (Aligned with Task E & R1/R3)
# ==============================================================================
def get_triage_decision(top_class: str, top_conf: float, conf_threshold: float):
    """
    Applies the explicit 3-way clinical triage rule:
      1. If max confidence < threshold -> DEFERRED (uncertain, send to dermatologist)
      2. Else if predicted class is high-concern (mel, bcc, akiec) -> REFERRED (send to dermatologist)
      3. Else -> NOT REFERRED (confident benign lesion)
    """
    if top_conf < conf_threshold:
        return (
            "DEFERRED",
            "Uncertain Prediction — Send to Dermatologist",
            f"Top confidence ({top_conf:.1%}) is below the calibrated deferral threshold ({conf_threshold:.0%}). Per safety rule R3, uncertain cases are deferred for specialist review.",
            "#f0ad4e",
        )
    if top_class in HIGH_CONCERN_CLASSES:
        return (
            "REFERRED",
            "High-Concern Lesion — Send to Dermatologist",
            f"Predicted high-concern class '{top_class.upper()}' with {top_conf:.1%} confidence. Per safety rule R1/R2, high-concern lesions are immediately referred.",
            "#d9534f",
        )
    return (
        "NOT REFERRED",
        "Confident Benign Lesion — Routine Monitoring",
        f"Predicted lower-concern class '{top_class.upper()}' with {top_conf:.1%} confidence (>= {conf_threshold:.0%} threshold).",
        "#5cb85c",
    )


# ==============================================================================
# UI Layout
# ==============================================================================
st.error(
    "⚠️ **EDUCATIONAL PROTOTYPE ONLY — NOT FOR MEDICAL USE:** "
    "This tool is an academic machine learning prototype developed for AI4003 Applied Machine Learning. "
    "It is NOT a certified medical device and must NOT be used for clinical diagnosis or patient care decisions."
)

st.title("🔬 Reliable Skin-Lesion Triage System")
st.caption(
    "Leakage-Safe, Uncertainty-Aware Dermoscopic Screening Prototype | "
    "Locked Model: `resnet18_ham10000.pt` (CPU-Only Inference)"
)

# Load model once
try:
    model, model_size_mb = load_locked_model(LOCKED_MODEL_PATH)
except Exception as err:
    st.error(f"Failed to load locked model: {err}")
    st.stop()

# Sidebar: Optional Patient Metadata & Settings (Requirement G.i & G.iii)
st.sidebar.header("📋 Optional Patient Details")
st.sidebar.caption("You may leave any or all fields blank (Requirement R4).")

age_text = st.sidebar.text_input("Patient Age (years)", value="", placeholder="Leave blank if unknown")
sex_choice = st.sidebar.selectbox("Patient Sex", ["Leave blank / Unknown", "male", "female"])
loc_choice = st.sidebar.selectbox("Body Location (Localization)", LOCALIZATION_OPTIONS)

# Validate optional age gracefully without crashing
parsed_age = None
age_warning = None
if age_text.strip():
    try:
        val = float(age_text.strip())
        if val < 0 or val > 120:
            age_warning = "Age must be between 0 and 120; treating age as missing."
        else:
            parsed_age = val
    except ValueError:
        age_warning = f"Non-numeric age '{age_text}' ignored; treating age as missing."

if age_warning:
    st.sidebar.warning(age_warning)

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Triage Settings (Task E)")
conf_threshold = st.sidebar.slider(
    "Deferral Confidence Threshold",
    min_value=0.30,
    max_value=0.90,
    value=DEFAULT_CONF_THRESHOLD,
    step=0.05,
    help="Default 0.65 was selected on validation data in Task E (~20.2% test referral rate, 88.1% kept accuracy).",
)

st.sidebar.markdown("---")
st.sidebar.subheader("💻 System Compliance (R5)")
st.sidebar.write(f"**Device:** CPU (`torch.device('cpu')`)")
st.sidebar.write(f"**Locked Model:** `resnet18_ham10000.pt`")
st.sidebar.write(f"**Model Size:** `{model_size_mb:.2f} MB` (Limit: ≤ 100 MB)")

# Main Columns
left_col, right_col = st.columns([1, 1.3], gap="large")

with left_col:
    st.subheader("1. Upload Skin-Lesion Image")
    uploaded_file = st.file_uploader(
        "Upload a dermoscopic image (JPG, JPEG, PNG) — or any file to test error handling:",
        type=None,  # Allow any file type so we can demonstrate graceful handling of wrong inputs (G.iii)
    )

    pil_image = None
    if uploaded_file is not None:
        pil_image, err_msg = validate_and_load_image(uploaded_file)
        if err_msg:
            st.error(f"❌ **Invalid Input Handled Safely:** {err_msg}")
        else:
            st.image(pil_image, caption=f"Uploaded Image: {uploaded_file.name} ({pil_image.width}×{pil_image.height})", use_container_width=True)

    # Display patient metadata summary
    with st.expander("Patient Metadata Summary (Optional)", expanded=True):
        st.write(f"- **Age:** {int(parsed_age) if parsed_age is not None else 'Not provided (blank)'}")
        st.write(f"- **Sex:** {sex_choice if sex_choice != 'Leave blank / Unknown' else 'Not provided (blank)'}")
        st.write(f"- **Body Location:** {loc_choice if loc_choice != 'Leave blank / Unknown' else 'Not provided (blank)'}")
        st.caption("Note: The final locked checkpoint (`resnet18_ham10000.pt`) predicts strictly from the dermoscopic image, making it 100% immune to missing patient metadata (R4).")

with right_col:
    st.subheader("2. Triage Prediction & Explanation")

    if uploaded_file is None:
        st.info("👈 Upload a dermoscopic skin-lesion image on the left to run CPU triage.")
    elif pil_image is not None:
        # Measure end-to-end CPU inference + Grad-CAM time (Requirement G.ii & R5)
        t_start = time.perf_counter()

        input_tensor = EVAL_TRANSFORM(pil_image).unsqueeze(0)  # (1, 3, 224, 224) on CPU
        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).numpy()

        top_idx = int(np.argmax(probs))
        top_class = CLASSES[top_idx]
        top_conf = float(probs[top_idx])

        # Compute real Grad-CAM heatmap on CPU
        cam = compute_gradcam(model, input_tensor, top_idx)
        overlay_img = create_heatmap_overlay(pil_image, cam, alpha=0.45)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        # Triage Decision
        decision_label, decision_title, decision_reason, badge_color = get_triage_decision(
            top_class, top_conf, conf_threshold
        )

        st.markdown(
            f"""
            <div style="background-color: {badge_color}22; border-left: 6px solid {badge_color};
                        padding: 14px 18px; border-radius: 6px; margin-bottom: 16px;">
                <h3 style="margin: 0; color: {badge_color};">Decision: {decision_label} — {decision_title}</h3>
                <p style="margin: 6px 0 0 0; font-size: 15px;">{decision_reason}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Key Metrics Row
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Lesion Type", f"{top_class.upper()}", delta="High-Concern" if top_class in HIGH_CONCERN_CLASSES else "Benign")
        m2.metric("Confidence", f"{top_conf * 100:.2f}%")
        m3.metric("CPU Time Taken (R5)", f"{elapsed_ms:.1f} ms", delta="Passes ≤ 1000 ms" if elapsed_ms <= 1000 else "Over 1000 ms")

        st.write(f"**Full Diagnosis Name:** {CLASS_FULL_NAMES[top_class]}")

        # All 7 Class Probabilities (Requirement G.ii)
        st.markdown("#### Probabilities Across All 7 Classes")
        prob_df = pd.DataFrame({
            "Class Code": [c.upper() for c in CLASSES],
            "Lesion Type": [CLASS_FULL_NAMES[c] for c in CLASSES],
            "Risk Group": ["High-Concern" if c in HIGH_CONCERN_CLASSES else "Lower-Concern" for c in CLASSES],
            "Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
        }).sort_values("Probability (%)", ascending=False)

        st.bar_chart(prob_df.set_index("Class Code")["Probability (%)"])
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

        # Explanation: Grad-CAM Heatmap (Requirement G.ii)
        st.markdown("#### Visual Explanation (Grad-CAM Heatmap)")
        g1, g2 = st.columns(2)
        with g1:
            st.image(pil_image.resize((224, 224)), caption="Model Input (224×224)", use_container_width=True)
        with g2:
            st.image(overlay_img, caption=f"Grad-CAM Focus for {top_class.upper()}", use_container_width=True)
        st.caption(
            "Red/yellow regions indicate pixels with highest gradient attribution for the predicted class. "
            "Clinicians should verify that attention centers on lesion morphology rather than hair, rulers, or dark borders."
        )
