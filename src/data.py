from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .labels import CLASSES


class ReplaceUniformBackground:
    """Replace low-saturation uniform PlantVillage studio backgrounds with noise or black."""

    def __init__(self, mode="random_bg"):
        self.mode = mode

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.mode == "none":
            return img
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
        sat = hsv[..., 1]
        val = hsv[..., 2]
        # Leaf tissue has noticeable saturation or dark lesion/shadow value; studio sheet is low-sat mid-gray
        is_bg = (sat < 0.18) & (val > 0.25) & (val < 0.88)
        if self.mode == "remove":
            replacement = np.zeros_like(rgb)
        else:  # random_bg: solid random RGB + mild spatial noise
            base_color = np.random.uniform(0.0, 1.0, size=(1, 1, 3)).astype(np.float32)
            noise = np.random.normal(0.0, 0.08, size=rgb.shape).astype(np.float32)
            replacement = np.clip(base_color + noise, 0.0, 1.0)
        out = np.where(is_bg[..., None], replacement, rgb)
        return Image.fromarray((out * 255.0).astype(np.uint8))


def image_transform(size=224, training=False, aug_mode="basic", bg_mode="none"):
    steps = []
    if training and bg_mode != "none":
        steps.append(ReplaceUniformBackground(mode=bg_mode))
    elif not training and bg_mode == "remove":
        steps.append(ReplaceUniformBackground(mode="remove"))

    if training and aug_mode == "field":
        steps += [
            transforms.RandomResizedCrop(size, scale=(0.55, 1.0), ratio=(0.85, 1.15), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(35),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.03),
        ]
    else:
        steps.append(transforms.Resize((size, size), antialias=True))
        if training:
            steps += [
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1),
            ]

    steps += [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]

    if training and aug_mode == "field":
        steps.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))

    return transforms.Compose(steps)


class LeafDataset(Dataset):
    def __init__(self, manifest, split, size=224, training=False, aug_mode="basic", bg_mode="none"):
        frame = pd.read_csv(manifest)
        self.rows = frame[frame.split == split].reset_index(drop=True)
        if self.rows.empty:
            raise ValueError(f"No rows for split '{split}' in {manifest}")
        if set(self.rows.label) - set(CLASSES):
            raise ValueError("Manifest contains unsupported labels. Check src/labels.py.")
        self.transform = image_transform(size, training, aug_mode=aug_mode, bg_mode=bg_mode)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        if not Path(row.path).is_file():
            raise FileNotFoundError(f"{row.path} is missing. Prepare the images before training.")
        with Image.open(row.path) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return tensor, CLASSES.index(row.label), row.path
