# Try a leaf (web demo)

Upload a leaf photo and see the model's scores for all six labels, a heatmap of where the model looked (Grad-CAM, ResNet checkpoints only), and how often that prediction was correct on lab photos and on field photos.

## Run

From the repository root:

```bat
conda activate leaf-project
python -m pip install gradio
python app/app.py --checkpoint "%USERPROFILE%\leaf-health-runs\finetuned\best.pt"
```

It might prompt you to install a couple things, all safe.

Open the link it prints (usually http://127.0.0.1:7860). Add `--share` to get a temporary public link.

The reliability numbers come from `results/finetuned_01`. If you use a different checkpoint, point `--results` at that run's folder so the numbers match the model.
