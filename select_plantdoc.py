
from pathlib import Path
import pandas as pd

# Load the existing PlantDoc annotations
train = pd.read_csv("data/cache/plantdoc/train_labels.csv")
test = pd.read_csv("data/cache/plantdoc/test_labels.csv")

classes = [
    "Potato leaf early blight",
    "Potato leaf late blight",
    "Tomato Early blight leaf",
    "Tomato leaf late blight"
]

# Keep compatible labels and exclude TEST filenames
data = train[
    train["class"].isin(classes)
    & ~train["filename"].isin(test["filename"])
].copy()

# Exclude photographs with multiple target disease labels
counts = data.groupby("filename")["class"].transform("nunique")
data = data[counts == 1].copy()

# Choose the largest annotated leaf per photograph
data["area"] = (
    (data["xmax"] - data["xmin"])
    * (data["ymax"] - data["ymin"])
)
data = data.sort_values("area", ascending=False)
data = data.drop_duplicates("filename")

# Select 20 photographs per disease category
selected = data.groupby("class", group_keys=False).sample(
    n=20, random_state=42
)

# Save a separate selection file
output = Path("data/plantdoc_expanded")
output.mkdir(parents=True, exist_ok=True)
selected.to_csv(output / "selected_annotations.csv", index=False)

print(selected["class"].value_counts())
print("Total selected:", len(selected))
