"""Train a model and select its checkpoint using validation macro-F1."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from .data import LeafDataset
from .labels import CLASSES
from .models import build_model, load_checkpoint, set_training_mode


def compute_class_weights(rows, device):
    counts = np.array([(rows.label == cls).sum() for cls in CLASSES], dtype=np.float32)
    weights = (counts.sum() / np.maximum(counts, 1.0)) ** 0.5
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train(args):
    if args.init is not None:
        args.init = args.init.expanduser()
    if args.out is not None:
        args.out = args.out.expanduser()

    if min(args.epochs, args.batch_size) < 1:
        raise ValueError("Epochs and batch size must be positive.")
    if (args.model == "finetuned") != (args.init is not None):
        raise ValueError("Supply --init with the frozen checkpoint for the finetuned run only.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    digest = hashlib.sha256(args.manifest.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    training = LeafDataset(args.manifest, "train", training=True, aug_mode=args.aug_mode, bg_mode=args.bg_mode)
    val_bg = "remove" if args.bg_mode == "remove" else "none"
    validation = LeafDataset(args.manifest, "val", training=False, aug_mode="basic", bg_mode=val_bg)

    for dataset in (training, validation):
        for path in dataset.rows.path:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Missing image: {path}. Run python -m src.prepare_data from this repository folder.")

    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size)

    model = build_model(args.model, pretrained=(args.model == "frozen"))
    if args.init:
        _, previous = load_checkpoint(args.init)
        if previous["model"] != "frozen" or previous["manifest_sha256"] != digest:
            raise ValueError("Use a frozen checkpoint trained on this same manifest.")
        model.load_state_dict(previous["weights"])
    model.to(device)

    lr = 1e-4 if args.model == "finetuned" else 1e-3
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=args.weight_decay,
    )
    class_weights = compute_class_weights(training.rows, device) if args.class_weighted else None
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    if args.out is None:
        args.out = Path.home() / "leaf-health-runs" / args.model
    args.out = args.out.resolve()
    if args.out.exists():
        raise FileExistsError(f"Run folder already exists: {args.out}. Choose a fresh path using --out.")
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Saving this run in {args.out}", flush=True)

    config = {
        "model": args.model,
        "classes": CLASSES,
        "size": 224,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": lr,
        "weight_decay": args.weight_decay,
        "aug_mode": args.aug_mode,
        "bg_mode": args.bg_mode,
        "class_weighted": args.class_weighted,
        "label_smoothing": args.label_smoothing,
        "manifest": args.manifest.as_posix(),
        "manifest_sha256": digest,
        "init": str(args.init) if args.init else None,
        "device": str(device),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))

    best_f1 = -1.0
    history = []
    print(f"{len(training)} training / {len(validation)} validation images on {device}")
    for epoch in range(1, args.epochs + 1):
        set_training_mode(model, args.model)
        cumulative_loss = 0.0
        for images, targets, _ in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()
            cumulative_loss += loss.item() * len(targets)

        model.eval()
        actual, predicted = [], []
        with torch.inference_mode():
            for images, targets, _ in val_loader:
                actual.extend(targets.tolist())
                predicted.extend(model(images.to(device)).argmax(1).cpu().tolist())
        score = float(f1_score(actual, predicted, labels=range(len(CLASSES)),
                               average="macro", zero_division=0))
        history.append(dict(epoch=epoch, train_loss=cumulative_loss / len(training), val_macro_f1=score))
        pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
        if score > best_f1:
            best_f1 = score
            tmp = args.out / "best.tmp"
            torch.save({**config, "weights": model.state_dict(), "epoch": epoch,
                        "val_macro_f1": score}, tmp)
            tmp.replace(args.out / "best.pt")
            print(f"Saved best checkpoint: {args.out / 'best.pt'}", flush=True)
        print(f"Epoch {epoch:02d} | loss {history[-1]['train_loss']:.3f} | val macro-F1 {score:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["baseline", "course_residual", "frozen", "finetuned"], default="baseline")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--init", type=Path)
    parser.add_argument("--out", type=Path, help="New run folder. Default: ~/leaf-health-runs/<model>.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aug-mode", choices=["basic", "field"], default="basic")
    parser.add_argument("--bg-mode", choices=["none", "remove", "random_bg"], default="none")
    parser.add_argument("--class-weighted", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    train(parser.parse_args())
