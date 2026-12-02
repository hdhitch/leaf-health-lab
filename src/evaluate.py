"""Write one row per prediction, metrics and a confusion matrix for a saved model."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
import torch
from torch.utils.data import DataLoader

from .data import LeafDataset
from .labels import CLASSES, display_name
from .models import load_checkpoint


def summarize(frame, out, title):
    truth = frame.true_label
    pred = frame.pred_label
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, pred, labels=CLASSES, zero_division=0)
    per_class = pd.DataFrame(dict(label=CLASSES, support=support, precision=precision,
                                  recall=recall, f1=f1))
    per_class.loc[per_class.support == 0, ["recall", "f1"]] = np.nan
    per_class.to_csv(out / "per_class.csv", index=False)
    true_parts = truth.str.split("___", expand=True)
    pred_parts = pred.str.split("___", expand=True)
    metrics = {"sample_count": len(frame), "joint_accuracy": float((truth == pred).mean()),
               "crop_accuracy": float((true_parts[0] == pred_parts[0]).mean()),
               "condition_accuracy": float((true_parts[1] == pred_parts[1]).mean()),
               "macro_f1_supported_classes": float(per_class.f1.mean())}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    frame.to_csv(out / "predictions.csv", index=False)
    frame[truth != pred].sort_values("score", ascending=False).to_csv(out / "errors.csv", index=False)
    cm = confusion_matrix(truth, pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    display = ConfusionMatrixDisplay(cm, display_labels=[display_name(c) for c in CLASSES])
    display.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=40, values_format="d")
    ax.set_title(title)
    fig.savefig(out / "confusion.png", dpi=160)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


def evaluate(args):
    args.checkpoint = args.checkpoint.expanduser()
    if args.out is not None:
        args.out = args.out.expanduser()

    model, state = load_checkpoint(args.checkpoint)
    if args.split != "external":
        digest = hashlib.sha256(args.manifest.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if state["manifest_sha256"] != digest:
            raise ValueError("Internal evaluation must use the training run's manifest.")

    # Match validation preprocessing from training unless explicitly overridden
    trained_bg = state.get("bg_mode", "none")
    default_eval_bg = "remove" if trained_bg == "remove" else "none"
    eval_bg = args.bg_mode if args.bg_mode is not None else default_eval_bg

    dataset = LeafDataset(args.manifest, args.split, size=state["size"], training=False, bg_mode=eval_bg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    rows = []
    with torch.inference_mode():
        for images, targets, paths in DataLoader(dataset, batch_size=32):
            scores, indices = model(images.to(device)).softmax(1).max(1)
            for path, actual, pred, score in zip(paths, targets.tolist(), indices.tolist(), scores.tolist()):
                rows.append((path, CLASSES[actual], CLASSES[pred], score))
    out = args.out or args.checkpoint.parent / args.split
    out.mkdir(parents=True, exist_ok=True)
    run_name = args.checkpoint.parent.name
    summarize(pd.DataFrame(rows, columns=["path", "true_label", "pred_label", "score"]),
              out, f"{run_name} | {args.split} | {len(rows)} leaf images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--split", choices=["val", "test", "external"], default="val")
    parser.add_argument("--bg-mode", choices=["none", "remove"], default=None)
    parser.add_argument("--out", type=Path)
    evaluate(parser.parse_args())
