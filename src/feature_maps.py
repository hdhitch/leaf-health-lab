"""Inspect one leaf using the RGB feature-map probe from CSCI 576 Assignment 2c."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import torch

from .data import image_transform
from .labels import CLASSES, display_name
from .models import load_checkpoint


def plot_maps(checkpoint, image_path, output):
    model, state = load_checkpoint(checkpoint)
    if state["model"] not in {"baseline", "course_residual"}:
        raise ValueError("This probe reads the stages of baseline and course_residual.")
    with Image.open(image_path) as image:
        leaf = ImageOps.exif_transpose(image).convert("RGB")
    x = image_transform(state["size"])(leaf).unsqueeze(0)
    stages = {2: "First pool", 5: "Second pool"}
    if state["model"] == "course_residual":
        stages[6] = "After skip addition"
    columns = 4
    fig, axes = plt.subplots(len(stages), columns + 1, figsize=(10, 2.2 * len(stages)),
                             layout="constrained", squeeze=False)
    with torch.inference_mode():
        row = 0
        for i, layer in enumerate(model):
            x = layer(x)
            if i not in stages:
                continue
            axes[row, 0].text(0.02, 0.65, stages[i], fontsize=11, wrap=True)
            axes[row, 0].text(0.02, 0.44, f"{x.shape[2]} × {x.shape[3]}")
            for j in range(columns):
                # Assignment 2c's probe: display three feature channels as one RGB tile.
                c0 = 3 * j
                rgb = x[0, c0:c0 + 3]
                rgb = rgb - rgb.min()
                maxv = rgb.max().item()
                if maxv > 0:
                    rgb = rgb / maxv
                axes[row, j + 1].imshow(rgb.permute(1, 2, 0).numpy())
                if row == 0:
                    axes[row, j + 1].set_title(f"Channels {c0}–{c0 + 2}", fontsize=10)
            row += 1
    for ax in axes.flat:
        ax.set_axis_off()
    predicted = display_name(CLASSES[x.argmax(1).item()])
    fig.suptitle(f"{state['model']}  |  Predicted {predicted}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot_maps(args.checkpoint, args.image, args.out)
