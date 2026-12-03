import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class HAM10000Dataset(Dataset):
    def __init__(self, csv_path, img_dir):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.cls_map = {c: i for i, c in enumerate(CLASSES)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(os.path.join(self.img_dir, f"{row['image_id']}.jpg")).convert("RGB")
        return TFM(img), torch.tensor(self.cls_map[row["dx"]], dtype=torch.long)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_weights(train_csv, power, device):
    if power <= 0:
        return None
    labels = pd.read_csv(train_csv)["dx"].map({c: i for i, c in enumerate(CLASSES)}).values
    counts = np.maximum(np.bincount(labels, minlength=len(CLASSES)), 1.0)
    w = np.power(len(labels) / (len(CLASSES) * counts), power)
    return torch.tensor(w, dtype=torch.float32, device=device)


def run_exp(power, seed, epochs, train_loader, val_loader, train_csv, device):
    set_seed(seed)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=get_weights(train_csv, power, device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            preds.extend(model(x).argmax(1).cpu().numpy())
            targets.extend(y.numpy())

    return {
        "acc": accuracy_score(targets, preds) * 100,
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(targets, preds, average="weighted", zero_division=0),
        "state": model.state_dict(),
    }


def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}", flush=True)
    if use_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    train_csv = os.path.join(ROOT, "data", "processed", "train_split.csv")
    val_csv = os.path.join(ROOT, "data", "processed", "val_split.csv")
    img_dir = os.path.join(ROOT, "data", "raw", "images")

    train_loader = DataLoader(
        HAM10000Dataset(train_csv, img_dir), batch_size=32, shuffle=True, pin_memory=use_cuda
    )
    val_loader = DataLoader(
        HAM10000Dataset(val_csv, img_dir), batch_size=32, shuffle=False, pin_memory=use_cuda
    )

    variants = [
        ("baseline_unweighted", 0.0),
        ("ablated_sqrt_weights", 0.5),
        ("novel_full_class_weights", 1.0),
    ]
    seeds, epochs = [42, 123], 2

    best_state, best_f1 = None, -1.0
    lines = ["=== Task D Ablation Summary (Accuracy & F1 Scores) ==="]

    for name, power in variants:
        run_res = []
        for seed in seeds:
            r = run_exp(power, seed, epochs, train_loader, val_loader, train_csv, device)
            print(
                f"[{name}] seed={seed} -> Acc: {r['acc']:.2f}% | "
                f"Macro F1: {r['macro_f1']:.4f} | Weighted F1: {r['weighted_f1']:.4f}",
                flush=True,
            )
            run_res.append(r)
            if name == "novel_full_class_weights" and r["macro_f1"] > best_f1:
                best_f1, best_state = r["macro_f1"], r["state"]

        mean_acc = float(np.mean([x["acc"] for x in run_res]))
        mean_mf1 = float(np.mean([x["macro_f1"] for x in run_res]))
        mean_wf1 = float(np.mean([x["weighted_f1"] for x in run_res]))

        block = (
            f"\nVariant: {name}\n"
            f"  Mean Val Accuracy : {mean_acc:.2f}%\n"
            f"  Mean Macro F1     : {mean_mf1:.4f}\n"
            f"  Mean Weighted F1  : {mean_wf1:.4f}"
        )
        print(block, flush=True)
        lines.append(block)

    if best_state is not None:
        os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
        ckpt = os.path.join(ROOT, "models", "novel_weighted_model.pth")
        torch.save(best_state, ckpt)
        print(f"\nSaved best novel model weights to {ckpt}", flush=True)

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    report_path = os.path.join(ROOT, "reports", "task_d_ablation.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SUCCESS] Saved results to {report_path}", flush=True)


if __name__ == "__main__":
    main()