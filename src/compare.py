"""Plot recall for classes with examples in both evaluation sets."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .labels import display_name


def compare(internal, external, out):
    lab = pd.read_csv(internal).query("support > 0")
    field = pd.read_csv(external).query("support > 0")
    both = lab.merge(field, on="label", suffixes=("_lab", "_field"), validate="one_to_one")
    if both.empty:
        raise ValueError("No shared classes with labeled examples.")
    x = np.arange(len(both))
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.bar(x - .19, both.recall_lab, .38, label="PlantVillage", color="#176f62")
    ax.bar(x + .19, both.recall_field, .38, label="PlantDoc", color="#cc7241")
    names = [f"{display_name(r.label)}\n({r.support_lab} / {r.support_field})" for r in both.itertuples()]
    ax.set_xticks(x, names, rotation=15, ha="right")
    ax.set(ylabel="Recall", ylim=(0, 1.05), title="Recall on controlled and independent leaf photos",
           xlabel="Counts beneath each class show PlantVillage / PlantDoc")
    ax.legend()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("internal", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures/recall_comparison.png"))
    args = parser.parse_args()
    compare(args.internal, args.external, args.out)
