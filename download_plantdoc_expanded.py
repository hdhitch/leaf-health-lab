
from pathlib import Path
from urllib.parse import quote
import pandas as pd
from PIL import Image

from src.prepare_data import download
from src.prepare_plantdoc import BASE

# Read the 80 selected image annotations
df = pd.read_csv(
    "data/plantdoc_expanded/selected_annotations.csv"
)

# Separate folder for the additional photographs
output = Path("data/plantdoc_expanded/originals")
output.mkdir(parents=True, exist_ok=True)

for i, row in df.iterrows():
    filename = str(row["filename"])
    extension = Path(filename).suffix or ".jpg"

    # Download one original photograph
    target = output / f"photo_{i:03d}{extension}"
    url = f"{BASE}/TRAIN/{quote(filename, safe='')}"
    download(url, target)

    # Verify the downloaded image dimensions
    with Image.open(target) as image:
        expected = (int(row["width"]), int(row["height"]))
        if image.size != expected:
            raise ValueError(
                f"Dimension mismatch: {filename}"
            )

    print(f"Downloaded {i + 1}/{len(df)}: {filename}")

print("Download and dimension checks completed!")
