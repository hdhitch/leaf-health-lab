from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from .labels import CLASSES


def image_transform(size=224, training=False):
    steps = [transforms.Resize((size, size), antialias=True)]
    if training:
        steps += [transforms.RandomHorizontalFlip(),
                  transforms.ColorJitter(brightness=0.1)]
    steps += [transforms.ToTensor(),
              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    return transforms.Compose(steps)


class LeafDataset(Dataset):
    def __init__(self, manifest, split, size=224, training=False):
        frame = pd.read_csv(manifest)
        self.rows = frame[frame.split == split].reset_index(drop=True)
        if self.rows.empty:
            raise ValueError(f"No rows for split '{split}' in {manifest}")
        if set(self.rows.label) - set(CLASSES):
            raise ValueError("Manifest contains unsupported labels. Check src/labels.py.")
        self.transform = image_transform(size, training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        if not Path(row.path).is_file():
            raise FileNotFoundError(f"{row.path} is missing. Prepare the images before training.")
        with Image.open(row.path) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return tensor, CLASSES.index(row.label), row.path
