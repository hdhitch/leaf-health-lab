"""Stable label order for datasets, checkpoints, plots, and the demo."""
CLASSES = [
    "Potato___healthy", "Potato___Early_blight", "Potato___Late_blight",
    "Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight",
]


def display_name(label):
    crop, condition = label.split("___")
    return f"{crop} · {condition.replace('_', ' ').lower()}"
