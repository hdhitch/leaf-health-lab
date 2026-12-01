"""Choose an image in a desktop window or pass one on the command line."""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from .data import image_transform
from .labels import CLASSES, display_name
from .models import load_checkpoint


def predict(image, model, size):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    with torch.inference_mode():
        scores = model(image_transform(size)(rgb).unsqueeze(0)).softmax(1)[0]
    index = scores.argmax().item()
    return f"{display_name(CLASSES[index])}   |   Model score {scores[index]:.1%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    model, state = load_checkpoint(args.checkpoint)
    if args.image:
        with Image.open(args.image) as image:
            print(predict(image, model, state["size"]))
        return

    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk
    window = tk.Tk()
    window.title("Plant health classifier")
    tk.Label(window, text="Choose a close-up of one tomato or potato leaf.", padx=14, pady=8).pack()
    tk.Label(window, text="Possible labels include healthy, early blight, and late blight.").pack()
    preview = tk.Label(window)
    preview.pack()
    result = tk.StringVar()
    tk.Label(window, textvariable=result, pady=8).pack()

    def choose():
        path = filedialog.askopenfilename(filetypes=[("Leaf images", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")])
        if not path:
            return
        try:
            with Image.open(path) as image:
                result.set(predict(image, model, state["size"]))
                thumb = ImageOps.exif_transpose(image).convert("RGB")
                thumb.thumbnail((400, 300))
                preview.image = ImageTk.PhotoImage(thumb)
                preview.configure(image=preview.image)
        except OSError as error:
            messagebox.showerror("Image could not be opened", str(error))

    tk.Button(window, text="Choose image", command=choose).pack(pady=10)
    tk.Label(window, text="The model always selects one of its six classes.").pack(pady=5)
    window.mainloop()


if __name__ == "__main__":
    main()
