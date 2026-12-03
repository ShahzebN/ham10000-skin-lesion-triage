from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 7
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

BASE_DIR = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "models" / "resnet18_ham10000.pt"
REPORT_FILE = BASE_DIR / "reports" / "task_e_simple.txt"


class Ham10000Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_paths: dict[str, Path], transform=None):
        self.df = df.reset_index(drop=True)
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        img = Image.open(self.image_paths[img_id]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = int(LABEL_TO_IDX[str(row["dx"])])
        return img, label


def find_metadata_and_images(data_dir: Path):
    csv_candidates = list(data_dir.rglob("*metadata*.csv")) + list(data_dir.rglob("*HAM10000*.csv"))
    if not csv_candidates:
        csv_candidates = list(data_dir.rglob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"No HAM10000 CSV metadata found under {data_dir}")

    df = pd.read_csv(csv_candidates[0])
    required_cols = {"image_id", "dx"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV {csv_candidates[0]} missing columns {required_cols}. Found: {list(df.columns)}")

    df = df[df["dx"].isin(LABEL_TO_IDX)].copy()

    image_paths = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in data_dir.rglob(ext):
            image_paths[p.stem] = p

    df = df[df["image_id"].astype(str).isin(image_paths)].copy()
    if df.empty:
        raise FileNotFoundError(f"No matching lesion images found under {data_dir}")

    return df, image_paths


def grouped_train_val_test_split(df: pd.DataFrame, seed: int = 42):
    """
    Splits by lesion_id (if present) or image_id so no lesion appears in more than one split.
    Uses a deterministic 70% train / 15% val / 15% test split.
    """
    group_col = "lesion_id" if "lesion_id" in df.columns else "image_id"
    rng = np.random.default_rng(seed)
    unique_groups = df[group_col].astype(str).unique().to_numpy()
    rng.shuffle(unique_groups)

    n = len(unique_groups)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_groups = set(unique_groups[:n_train])
    val_groups = set(unique_groups[n_train : n_train + n_val])
    test_groups = set(unique_groups[n_train + n_val :])

    groups_series = df[group_col].astype(str)
    train_df = df[groups_series.isin(train_groups)]
    val_df = df[groups_series.isin(val_groups)]
    test_df = df[groups_series.isin(test_groups)]
    return train_df, val_df, test_df


def build_trained_resnet18(train_loader: DataLoader, val_loader: DataLoader, epochs: int = 5, lr: float = 3e-4):
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(DEVICE)

    # Tempered class weights (power=0.5) on training counts
    train_labels = []
    for _, y in train_loader:
        train_labels.append(y.numpy())
    counts = np.bincount(np.concatenate(train_labels), minlength=NUM_CLASSES).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    total_n = counts.sum()
    raw_weights = (total_n / (NUM_CLASSES * counts)) ** 0.5
    weight_tensor = torch.tensor(raw_weights, dtype=torch.float32, device=DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_acc = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(y)

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)
                preds = model(x).argmax(dim=1)
                val_correct += int((preds == y).sum().item())
                val_total += len(y)

        val_acc = val_correct / max(val_total, 1)
        avg_loss = train_loss / max(len(train_loader.dataset), 1)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2%}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved trained weights to: {MODEL_PATH}")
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


def pick_val_threshold(val_probs: np.ndarray, target_refer: float = 0.20) -> float:
    conf = val_probs.max(axis=1)
    best_t = 0.50
    for t in np.linspace(0.1, 0.9, 81):
        if abs(float((conf < t).mean()) - target_refer) < abs(float((conf < best_t).mean()) - target_refer):
            best_t = float(t)
    return best_t


def main():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    df, image_paths = find_metadata_and_images(DATA_DIR)
    train_df, val_df, test_df = grouped_train_val_test_split(df, seed=42)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    stress_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(brightness=0.5, contrast=0.4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(Ham10000Dataset(train_df, image_paths, train_tf), batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(Ham10000Dataset(val_df, image_paths, eval_tf), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(Ham10000Dataset(test_df, image_paths, eval_tf), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    stress_loader = DataLoader(Ham10000Dataset(test_df, image_paths, stress_tf), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = build_trained_resnet18(train_loader, val_loader, epochs=5, lr=3e-4)

    val_probs, val_targets = get_probs_and_targets(model, val_loader)
    test_probs, test_targets = get_probs_and_targets(model, test_loader)
    stress_probs, stress_targets = get_probs_and_targets(model, stress_loader)

    thresh = pick_val_threshold(val_probs, target_refer=0.20)
    val_conf = val_probs.max(axis=1)
    val_preds = val_probs.argmax(axis=1)
    val_kept = val_conf >= thresh

    test_conf = test_probs.max(axis=1)
    test_preds = test_probs.argmax(axis=1)
    test_kept = test_conf >= thresh

    stress_preds = stress_probs.argmax(axis=1)

    lines = [
        "TASK E SUMMARY: CALIBRATION, REFERRAL & STRESS TEST (REAL HAM10000)",
        f"Device: {DEVICE}",
        f"Splits (grouped): train={len(train_df)}, val={len(val_df)}, test={len(test_df)}",
        f"Val ECE: {ece_score(val_probs, val_targets):.4f} | Test ECE: {ece_score(test_probs, test_targets):.4f} | Stress ECE: {ece_score(stress_probs, stress_targets):.4f}",
        f"Val Threshold: {thresh:.2f} | Val Refer: {float((~val_kept).mean()):.2%} | Val Kept Acc: {float((val_preds[val_kept] == val_targets[val_kept]).mean()):.2%}",
        f"Test Full Acc: {float((test_preds == test_targets).mean()):.2%} | Test Refer: {float((~test_kept).mean()):.2%} | Test Kept Acc: {float((test_preds[test_kept] == test_targets[test_kept]).mean()):.2%}",
        f"Stress Test Full Acc: {float((stress_preds == stress_targets).mean()):.2%}",
        "",
        "Test Referral Curve (Threshold | Referral Rate | Kept Acc):",
    ]
    for t in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        kept = test_conf >= t
        rr = float((~kept).mean())
        ka = float((test_preds[kept] == test_targets[kept]).mean()) if kept.any() else 0.0
        lines.append(f"  thresh={t:.2f} -> refer={rr:.2%}, kept_acc={ka:.2%}")

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved real Task E report to: {REPORT_FILE}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()