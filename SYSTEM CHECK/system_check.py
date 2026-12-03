from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 7
BASE_DIR = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
MODEL_PATH = BASE_DIR / "models" / "resnet18_ham10000.pt"
TASK_E_REPORT = BASE_DIR / "reports" / "task_e_simple.txt"
OUT_REPORT = BASE_DIR / "reports" / "task_f_systems.txt"


def build_model() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(DEVICE)


def check_one_mistake_failures(model: nn.Module) -> list[str]:
    checks = []

    # Check 1: Checkpoint existence
    ckpt_ok = MODEL_PATH.exists()
    checks.append(f"[PASS] Checkpoint exists: {MODEL_PATH}" if ckpt_ok else f"[FAIL] Missing checkpoint: {MODEL_PATH}")
    if ckpt_ok:
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
        model.load_state_dict(state_dict)

    # Check 2: Eval mode & softmax probability sum == 1.0
    model.eval()
    sample_x = torch.randn(8, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        probs = F.softmax(model(sample_x), dim=1).cpu().numpy()
    prob_sums_ok = bool(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))
    checks.append(
        "[PASS] Softmax probabilities sum to 1.0 in eval mode"
        if prob_sums_ok
        else "[FAIL] Softmax probabilities do not sum to 1.0"
    )

    # Check 3: Unnormalized input sensitivity (shows why preprocessing matters)
    unnorm_x = torch.rand(8, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        unnorm_probs = F.softmax(model(unnorm_x), dim=1).cpu().numpy()
    max_diff = float(np.max(np.abs(probs - unnorm_probs)))
    checks.append(f"[INFO] Output shift between standard tensor and raw [0,1] tensor: max_diff={max_diff:.4f}")

    # Check 4: Task E report presence
    e_ok = TASK_E_REPORT.exists()
    checks.append(f"[PASS] Task E report present: {TASK_E_REPORT}" if e_ok else f"[WARN] Missing Task E report: {TASK_E_REPORT}")

    return checks


def main():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    model = build_model()
    failure_checks = check_one_mistake_failures(model)

    lines = [
        "PART F SUMMARY: SYSTEM DEPENDENCIES, FAILURE CHECKS & TRADE-OFFS",
        f"Device: {DEVICE} | GPU: {gpu_name} | VRAM: {vram_mb} MB",
        "",
        "Pipeline Dependencies:",
        "  Data/Splits -> ResNet18 Training (weighted CE) -> Checkpoint -> Calibration/Referral (Task E) -> Triage Decision",
        "",
        "One-Mistake Failure Checks:",
    ]
    lines.extend([f"  {c}" for c in failure_checks])
    lines.extend([
        "",
        "Key Trade-Offs:",
        "  - Higher confidence referral threshold raises kept accuracy but increases human referral load.",
        "  - Tempered class weighting balances minority classes without destabilizing short training.",
        "  - ResNet18 balances training speed and accuracy on local GPU hardware.",
    ])

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Part F report to: {OUT_REPORT}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()