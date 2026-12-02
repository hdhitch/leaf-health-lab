"""Prepare an independent test with one annotated leaf per source photo."""
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from PIL import Image

from .prepare_data import download

BASE = ("https://raw.githubusercontent.com/pratikkayal/PlantDoc-Object-Detection-Dataset/"
        "4730a233a555b30ee98e0879c63ad25d82407455")
LABEL_MAP = {
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Tomato leaf": "Tomato___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf late blight": "Tomato___Late_blight",
}


def prepare():
    annotations = Path("data/cache/plantdoc/test_labels.csv")
    download(f"{BASE}/test_labels.csv", annotations)
    boxes = pd.read_csv(annotations)
    boxes = boxes[boxes["class"].isin(LABEL_MAP)].copy()
    boxes["area"] = (boxes.xmax - boxes.xmin) * (boxes.ymax - boxes.ymin)
    # Fix the choice before inference; multiple leaves in one photo are correlated.
    selected = boxes.sort_values("area", ascending=False, kind="stable").drop_duplicates("filename")
    output = Path("data/plantdoc_crops")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, box in selected.sort_values("filename").iterrows():
        original = Path("data/cache/plantdoc") / f"photo_{index}.jpg"
        download(f"{BASE}/TEST/{quote(box.filename, safe='')}", original)
        target = output / f"crop_{index}.jpg"
        with Image.open(original) as image:
            width, height = image.size
            if (width, height) != (box.width, box.height):
                raise ValueError(f"Image dimensions disagree with annotation: {box.filename}")
            bounds = (max(0, int(box.xmin)), max(0, int(box.ymin)),
                      min(width, int(box.xmax)), min(height, int(box.ymax)))
            image.convert("RGB").crop(bounds).save(target, quality=95)
        label = LABEL_MAP[box["class"]]
        crop, condition = label.split("___")
        rows.append(dict(path=target.as_posix(), label=label, crop=crop, condition=condition,
                         leaf_group=box.filename, source="PlantDoc", split="external"))
    frame = pd.DataFrame(rows)
    frame.to_csv("data/plantdoc.csv", index=False)
    print(frame.label.value_counts())


if __name__ == "__main__":
    prepare()

LABEL_MAP = {
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Tomato leaf": "Tomato___healthy",  # verify exact string in src/labels.py
    "Tomato leaf": "Tomato___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf late blight": "Tomato___Late_blight",
}
