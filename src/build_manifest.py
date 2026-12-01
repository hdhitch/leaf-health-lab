"""Optional rebuild of the shipped manifest using published color split metadata."""
import argparse
import json
import random
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from .labels import CLASSES

REVISION = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"
BASE = f"https://huggingface.co/datasets/mohanty/PlantVillage/resolve/{REVISION}"


def build(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for name in ["splits/color_train.txt", "splits/color_test.txt", "leaf_grouping/leaf-map.json"]:
        target = cache / Path(name).name
        if not target.exists():
            temp = target.with_suffix(".part")
            urlretrieve(f"{BASE}/{name}", temp)
            temp.replace(target)
    lookup = json.loads((cache / "leaf-map.json").read_text(encoding="utf-8"))
    rows = []
    missing = 0
    for split in ["train", "test"]:
        for line in (cache / f"color_{split}.txt").read_text().splitlines():
            path = Path(line)
            label = path.parent.name
            if label not in CLASSES:
                continue
            key = path.stem.split("___")[-1].split("copy")[0].strip().lower()
            matches = [g for g in lookup.get(key, []) if g.startswith(label + ":::")]
            if len(matches) != 1:
                missing += 1
                continue
            crop, condition = label.split("___")
            rows.append((f"data/images/{label}/{path.name}", label, crop, condition,
                         matches[0], "PlantVillage", split))
    data = pd.DataFrame(rows, columns=["path", "label", "crop", "condition", "leaf_group", "source", "split"])
    test_groups = set(data.loc[data.split == "test", "leaf_group"])
    overlap = (data.split == "train") & data.leaf_group.isin(test_groups)
    print(f"Omitted {missing} images without a unique matching leaf ID and {overlap.sum()} training images sharing test IDs.")
    data = data.loc[~overlap].copy()
    rng = random.Random(42)
    for label in CLASSES:
        train = data[(data.split == "train") & (data.label == label)]
        groups = sorted(train.leaf_group.unique())
        rng.shuffle(groups)
        # Reserve about 15% of the training leaf groups from each class.
        validation = groups[:max(1, round(0.15 * len(groups)))]
        data.loc[data.leaf_group.isin(validation), "split"] = "val"
    if data.path.duplicated().any() or data.groupby("leaf_group").split.nunique().max() != 1:
        raise ValueError("Duplicate images or leaf groups crossing splits.")
    counts = pd.crosstab(data.label, data.split).reindex(index=CLASSES, columns=["train", "val", "test"])
    if counts.isna().any().any() or (counts == 0).any().any():
        raise ValueError("A class is missing from a split.")
    print(counts)
    return data.sort_values("path")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    frame = build(args.cache)
    frame.to_csv("data/manifest.csv", index=False, lineterminator="\n")
