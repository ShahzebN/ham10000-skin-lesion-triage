import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer


# 1. Advanced Multimodal Dataset Loader
class MultimodalDataset(Dataset):
    def __init__(self, csv_file, img_dir, preprocessor=None, is_train=True, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

        self.classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        # Extract features
        categorical_features = ['sex', 'localization']
        numeric_features = ['age']

        X_raw = self.df[categorical_features + numeric_features]
        self.labels = self.df['dx'].map(self.class_to_idx).values

        if is_train:
            # Fit preprocessor strictly on training data (Task C.iii)
            numeric_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            categorical_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
            self.preprocessor = ColumnTransformer(transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
            self.tabular_features = torch.tensor(self.preprocessor.fit_transform(X_raw), dtype=torch.float32)
        else:
            self.preprocessor = preprocessor
            self.tabular_features = torch.tensor(self.preprocessor.transform(X_raw), dtype=torch.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{row['image_id']}.jpg")

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        tab_feat = self.tabular_features[idx]
        label = self.labels[idx]

        return image, tab_feat, torch.tensor(label, dtype=torch.long)


# Import Pipeline locally for the dataset class
from sklearn.pipeline import Pipeline


# 2. Multimodal Fusion Neural Network Architecture
class MultimodalSkinModel(nn.Module):
    def __init__(self, tabular_dim):
        super(MultimodalSkinModel, self).__init__()
        # Image backbone (ResNet18)
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()  # Remove final classification layer to get feature embeddings

        # Combined classifier layer: ResNet features (512) + Tabular features
        self.classifier = nn.Sequential(
            nn.Linear(num_ftrs + tabular_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 7)  # 7 lesion classes
        )

    def forward(self, images, tabular):
        img_feats = self.resnet(images)
        combined = torch.cat((img_feats, tabular), dim=1)
        out = self.classifier(combined)
        return out


def train_multimodal():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    train_csv = os.path.join(project_root, "data", "processed", "train_split.csv")
    val_csv = os.path.join(project_root, "data", "processed", "val_split.csv")
    img_dir = os.path.join(project_root, "data", "raw", "images")

    # Load Train & Validation datasets
    train_dataset = MultimodalDataset(train_csv, img_dir, is_train=True, transform=transform)
    val_dataset = MultimodalDataset(val_csv, img_dir, preprocessor=train_dataset.preprocessor, is_train=False,
                                    transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

    tabular_dim = train_dataset.tabular_features.shape[1]
    model = MultimodalSkinModel(tabular_dim=tabular_dim).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Training Multimodal Fusion Model...")
    for epoch in range(2):  # Quick 2-epoch run
        model.train()
        correct, total = 0, 0
        for images, tabular, labels in train_loader:
            images, tabular, labels = images.to(device), tabular.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images, tabular)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = correct / total

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, tabular, labels in val_loader:
                images, tabular, labels = images.to(device), tabular.to(device), labels.to(device)
                outputs = model(images, tabular)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = val_correct / val_total
        print(f"Epoch [{epoch + 1}/2] | Train Acc: {train_acc * 100:.2f}% | Val Acc: {val_acc * 100:.2f}%")

    # Save model
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(models_dir, "multimodal_model.pth"))
    print("Multimodal model saved successfully!")


if __name__ == "__main__":
    train_multimodal()