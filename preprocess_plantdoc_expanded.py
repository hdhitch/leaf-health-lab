
from pathlib import Path
import pandas as pd
from PIL import Image

from src.prepare_plantdoc import LABEL_MAP

# Load your selected annotations
data = pd.read_csv(
    "data/plantdoc_expanded/selected_annotations.csv"
)

original_dir = Path("data/plantdoc_expanded/originals")
crop_dir = Path("data/plantdoc_expanded/crops")
crop_dir.mkdir(parents=True, exist_ok=True)

rows = []

for i, row in data.iterrows():
    filename = str(row["filename"])
    extension = Path(filename).suffix or ".jpg"

    original = original_dir / f"photo_{i:03d}{extension}"
    target = crop_dir / f"crop_{i:03d}.jpg"

    # Use the bounding box from the annotation
    bounds = (
        int(row["xmin"]),
        int(row["ymin"]),
        int(row["xmax"]),
        int(row["ymax"])
    )

    # Open, verify, and crop the original image
    with Image.open(original) as image:
        expected = (int(row["width"]), int(row["height"]))
        if image.size != expected:
            raise ValueError(f"Size mismatch: {filename}")

        cropped = image.convert("RGB").crop(bounds)
        cropped.save(target, quality=95)

    # Map PlantDoc labels to Henry's model labels
    label = LABEL_MAP[row["class"]]
    plant, condition = label.split("___")

    rows.append({
        "path": target.as_posix(),
        "label": label,
        "crop": plant,
        "condition": condition,
        "leaf_group": filename,
        "source": "PlantDoc_TRAIN_external",
        "split": "external"
    })

# Save a separate evaluation manifest
manifest = pd.DataFrame(rows)
manifest.to_csv(
    "data/plantdoc_expanded/manifest.csv",
    index=False
)

print("Successfully prepared:", len(manifest))
print(manifest["label"].value_counts())
