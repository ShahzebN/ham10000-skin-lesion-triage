from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 7
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
BASE_DIR = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
REPORT_FILE = BASE_DIR / "reports" / "task_e_simple.txt"


def build_model(checkpoint_path: Path | None = None) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)
    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=DEVICE)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        else:
            model.load_state_dict(state)
    return model


@torch.no_grad()
def get_probs_and_targets(model: nn.Module, loader: DataLoader):
    model.eval()
    probs_list, targets_list = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        probs = F.softmax(model(x), dim=1).cpu().numpy()
        probs_list.append(probs)
        targets_list.append(y.numpy())
    return np.concatenate(probs_list), np.concatenate(targets_list)


def ece_score(probs: np.ndarray, targets: np.ndarray, bins: int = 10) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == targets).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (
            (conf >= edges[i]) & (conf <= edges[i + 1])
            if i == 0
            else (conf > edges[i]) & (conf <= edges[i + 1])
        )
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def pick_val_threshold(val_probs: np.ndarray, val_targets: np.ndarray, target_refer: float = 0.20):
    conf = val_probs.max(axis=1)
    best_t = 0.50
    for t in np.linspace(0.1, 0.9, 81):
        if abs(float((conf < t).mean()) - target_refer) < abs(float((conf < best_t).mean()) - target_refer):
            best_t = float(t)
    kept = conf >= best_t
    kept_acc = float((val_probs[kept].argmax(axis=1) == val_targets[kept]).mean()) if kept.any() else 0.0
    return best_t, float((~kept).mean()), kept_acc


def referral_curve(probs: np.ndarray, targets: np.ndarray):
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    curve = []
    for t in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        kept = conf >= t
        ref_rate = float((~kept).mean())
        kept_acc = float((preds[kept] == targets[kept]).mean()) if kept.any() else 0.0
        curve.append((t, ref_rate, kept_acc))
    return curve


def make_stress_loader(test_loader: DataLoader, brightness_scale: float = 0.75, contrast_scale: float = 0.80) -> DataLoader:
    """
    Creates a deterministic stress-test loader from existing test batches
    by adjusting brightness and contrast on image tensors.
    """
    stressed_x = []
    stressed_y = []
    for x, y in test_loader:
        mean_val = x.mean(dim=(-2, -1), keepdim=True)
        x_adj = (x - mean_val) * contrast_scale + mean_val
        x_adj = torch.clamp(x_adj * brightness_scale, -3.0, 3.0)
        stressed_x.append(x_adj)
        stressed_y.append(y)
    return DataLoader(
        TensorDataset(torch.cat(stressed_x, dim=0), torch.cat(stressed_y, dim=0)),
        batch_size=test_loader.batch_size or 32,
        shuffle=False,
    )


def run_task_e(
    model: nn.Module,
    val_loader: DataLoader,
    test_loader: DataLoader,
    stress_loader: DataLoader | None = None,
    target_refer: float = 0.20,
):
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if stress_loader is None:
        stress_loader = make_stress_loader(test_loader)

    val_probs, val_targets = get_probs_and_targets(model, val_loader)
    test_probs, test_targets = get_probs_and_targets(model, test_loader)
    stress_probs, stress_targets = get_probs_and_targets(model, stress_loader)

    thresh, val_ref, val_kept_acc = pick_val_threshold(val_probs, val_targets, target_refer=target_refer)

    val_ece = ece_score(val_probs, val_targets)
    test_ece = ece_score(test_probs, test_targets)
    stress_ece = ece_score(stress_probs, stress_targets)

    test_conf = test_probs.max(axis=1)
    test_preds = test_probs.argmax(axis=1)
    test_full_acc = float((test_preds == test_targets).mean())
    test_kept = test_conf >= thresh
    test_ref = float((~test_kept).mean())
    test_kept_acc = float((test_preds[test_kept] == test_targets[test_kept]).mean()) if test_kept.any() else 0.0

    stress_preds = stress_probs.argmax(axis=1)
    stress_full_acc = float((stress_preds == stress_targets).mean())

    curve = referral_curve(test_probs, test_targets)

    lines = [
        "TASK E SUMMARY: CALIBRATION, REFERRAL & STRESS TEST",
        f"Device: {DEVICE}",
        f"Val ECE: {val_ece:.4f} | Test ECE: {test_ece:.4f} | Stress ECE: {stress_ece:.4f}",
        f"Val Threshold: {thresh:.2f} | Val Refer: {val_ref:.2%} | Val Kept Acc: {val_kept_acc:.2%}",
        f"Test Full Acc: {test_full_acc:.2%} | Test Refer: {test_ref:.2%} | Test Kept Acc: {test_kept_acc:.2%}",
        f"Stress Test Full Acc: {stress_full_acc:.2%}",
        "",
        "Test Referral Curve (Threshold | Referral Rate | Kept Acc):",
    ]
    for t, rr, ka in curve:
        lines.append(f"  thresh={t:.2f} -> refer={rr:.2%}, kept_acc={ka:.2%}")

    lines.extend([
        "",
        "Plain-Language Takeaway:",
        "  - Lower ECE means confidence is closer to actual accuracy.",
        "  - Threshold is chosen on validation only, then tested on held-out test cases.",
        "  - Higher thresholds defer more unsure cases and usually raise kept accuracy.",
        "  - Stress testing checks how lighting shifts affect accuracy and calibration.",
    ])

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Task E report to: {REPORT_FILE}")
    print("\n".join(lines))


if __name__ == "__main__":
    import importlib.util

    # 1. Look for a saved .pt / .pth model checkpoint in models/ or src/Task D/
    ckpt_candidates = sorted(
        list((BASE_DIR / "models").glob("*.pt"))
        + list((BASE_DIR / "models").glob("*.pth"))
        + list((BASE_DIR / "src" / "Task D").glob("*.pt"))
        + list((BASE_DIR / "src" / "Task D").glob("*.pth"))
    )
    ckpt_path = ckpt_candidates[0] if ckpt_candidates else None
    print(f"Checkpoint found: {ckpt_path}")

    model = build_model(checkpoint_path=ckpt_path)

    # 2. Try loading real val/test loaders if a helper script exists in src/Task B or src/Task D
    val_loader = None
    test_loader = None
    for rel_py in ["src/Task B/data.py", "src/Task B/dataset.py", "src/Task D/train.py"]:
        py_path = BASE_DIR / rel_py
        if py_path.exists():
            spec = importlib.util.spec_from_file_location("task_loader_mod", py_path)
            mod = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(mod)
                if hasattr(mod, "get_dataloaders"):
                    loaders = mod.get_dataloaders()
                    if isinstance(loaders, (tuple, list)) and len(loaders) >= 2:
                        val_loader = loaders[1]
                        test_loader = loaders[2] if len(loaders) >= 3 else loaders[1]
                        break
            except Exception as exc:
                print(f"Skipping {rel_py}: {exc}")

    # 3. Fallback to dummy data only if real loaders weren't auto-detected
    if val_loader is None or test_loader is None:
        print("Using dummy loaders (pass your real val_loader and test_loader for final Task E numbers).")
        dummy_x = torch.randn(32, 3, 224, 224)
        dummy_y = torch.randint(0, NUM_CLASSES, (32,))
        val_loader = DataLoader(TensorDataset(dummy_x, dummy_y), batch_size=16)
        test_loader = DataLoader(TensorDataset(dummy_x, dummy_y), batch_size=16)

    run_task_e(model, val_loader, test_loader, target_refer=0.20)