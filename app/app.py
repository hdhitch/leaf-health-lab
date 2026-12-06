import argparse
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from matplotlib import colormaps
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import image_transform  # noqa: E402
from src.labels import CLASSES, display_name  # noqa: E402
from src.models import load_checkpoint  # noqa: E402

SETS = {"Lab photos (PlantVillage test)": "test", "Field photos (PlantDoc)": "external"}


def predict_with_heatmap(model, size, leaf):
    x = image_transform(size)(leaf).unsqueeze(0).requires_grad_(True)
    saved = {}
    hook = model.layer4.register_forward_hook(lambda m, i, o: saved.update(maps=o)) if hasattr(model, "layer4") else None
    try:
        logits = model(x)
    finally:
        if hook:
            hook.remove()
    probs = logits.softmax(1)[0].detach()
    index = probs.argmax().item()
    if not saved:
        return probs, index, None
    maps = saved["maps"]
    grads = torch.autograd.grad(logits[0, index], maps)[0]
    cam = (grads.mean((2, 3), keepdim=True) * maps).sum(1).relu()[0].detach()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return probs, index, cam.numpy()


def overlay(leaf, cam):
    leaf = leaf.copy()
    leaf.thumbnail((512, 512))
    small = Image.fromarray((cam * 255).astype("uint8")).resize(leaf.size, Image.BILINEAR)
    colored = colormaps["jet"](np.asarray(small) / 255.0)
    heat = Image.fromarray((colored[..., :3] * 255).astype("uint8"))
    return Image.blend(leaf, heat, 0.45)


def reliability(tables, label):
    lines = [f"**When the model says \"{display_name(label)}\":**", ""]
    for name, table in tables.items():
        row = table.loc[label]
        if row.support == 0:
            lines.append(f"- {name}: not measured (no {display_name(label)} photos in this set)")
            continue
        correct = round(row.support * row.recall)
        if row.precision == 0:
            lines.append(f"- {name}: never correct in this set")
            continue
        said = round(correct / row.precision)
        lines.append(f"- {name}: correct **{row.precision:.0%}** of the time ({correct} of {said})")
    return "\n".join(lines)


def find_examples():
    examples = []
    for manifest, split in [("data/manifest.csv", "test"), ("data/plantdoc.csv", "external")]:
        path = ROOT / manifest
        if not path.is_file():
            continue
        rows = pd.read_csv(path)
        rows = rows[(rows.split == split) & rows.path.map(lambda p: (ROOT / p).is_file())]
        examples += [str(ROOT / p) for p in rows.groupby("label").head(1).path]
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(os.path.expanduser("~")) / "leaf-health-runs" / "finetuned" / "best.pt"
    parser.add_argument("--checkpoint", type=Path, default=default)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "finetuned_01",
                        help="Run folder whose test/ and external/ per_class.csv match this checkpoint")
    parser.add_argument("--share", action="store_true", help="Create a temporary public link")
    args = parser.parse_args()

    model, state = load_checkpoint(args.checkpoint)
    tables = {name: pd.read_csv(args.results / folder / "per_class.csv", index_col="label")
              for name, folder in SETS.items() if (args.results / folder / "per_class.csv").is_file()}

    def run(image):
        if image is None:
            return None, None, ""
        leaf = ImageOps.exif_transpose(image).convert("RGB")
        probs, index, cam = predict_with_heatmap(model, state["size"], leaf)
        scores = {display_name(c): float(p) for c, p in zip(CLASSES, probs)}
        heatmap = overlay(leaf, cam) if cam is not None else None
        return scores, heatmap, reliability(tables, CLASSES[index]) if tables else ""

    with gr.Blocks(title="Leaf Health Lab") as demo:
        gr.Markdown("# Try a leaf\nUpload a close-up of **one tomato or potato leaf**. "
                    "The model always picks one of its six labels, even for unrelated images.")
        with gr.Row():
            image = gr.Image(type="pil", label="Leaf photo")
            heatmap = gr.Image(label="Where the model looked (red = most influence)")
        with gr.Row():
            scores = gr.Label(num_top_classes=6, label="Model scores")
            notes = gr.Markdown()
        examples = find_examples()
        if examples:
            gr.Examples(examples, inputs=image, label="Examples: lab photos first, then field photos")
        image.change(run, inputs=image, outputs=[scores, heatmap, notes])

    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
