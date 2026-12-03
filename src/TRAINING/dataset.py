import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class HAM10000Dataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

        # HAM10000 has 7 official classes
        self.classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = f"{row['image_id']}.jpg"
        img_path = os.path.join(self.img_dir, img_name)

        # Load image with PIL
        image = Image.open(img_path).convert('RGB')

        # Get label index
        label_str = row['dx']
        label = self.class_to_idx[label_str]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)