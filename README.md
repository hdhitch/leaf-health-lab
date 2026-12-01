# Leaf Health Lab

A CSCI 576 team project. Given one close-up leaf photo, predict one of six combinations: tomato or potato, each labeled healthy, early blight, or late blight. We compare a small CNN trained from scratch with two stages of ResNet-18 transfer learning. Our research question is whether improvements on controlled PlantVillage photos carry over to independent PlantDoc photos.

## First run in Windows Anaconda Prompt

Use the folder containing this README as the working directory. If you already use the `leaf-project` environment, activate it. For a new teammate, create it once with `conda create -n leaf-project python=3.12 -y`, activate it and run `python -m pip install -r requirements.txt`.

```bat
conda activate leaf-project
python -m src.prepare_data --quick
python -m src.train --model baseline --manifest data/quick.csv --epochs 1 --out "%USERPROFILE%\leaf-health-runs\quick"
python -m src.evaluate --checkpoint "%USERPROFILE%\leaf-health-runs\quick\best.pt" --manifest data/quick.csv
```

The Windows download includes all 5,070 selected PlantVillage photos locally. The quick check uses 72 of them. Teammates cloning from GitHub can run the same commands to download the 72 photos. A full preparation downloads the source archive if images are missing. Images are ignored by Git. The original color images are attributed to the PlantVillage authors and distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). [Dataset and credits](https://huggingface.co/datasets/mohanty/PlantVillage)

## Full training

```bat
python -m src.prepare_data
python -m src.train --model baseline --epochs 8
python -m src.train --model course_residual --epochs 8
python -m src.train --model frozen --epochs 8
python -m src.train --model finetuned --init "%USERPROFILE%\leaf-health-runs\frozen\best.pt" --epochs 5
```

Each default run saves to a folder under your user profile named `leaf-health-runs`, and training prints the absolute checkpoint path. Use `explorer "%USERPROFILE%\leaf-health-runs"` to open it. Choose a fresh `--out` folder for repeat experiments. For example, `--out "%USERPROFILE%\leaf-health-runs\baseline_12epochs"`. On macOS/Linux, use `$HOME/leaf-health-runs` in place of the Windows path. Train from the repository root. [Homework code and experiment design](COURSE-EXPERIMENT.md)

| Model | What learns | Starting point |
|---|---|---|
| Baseline CNN | Two convolution/pooling stages, adaptive pooling, linear classifier | Random initialization |
| Homework residual CNN | Baseline plus one residual block from Assignment 2c | Random initialization |
| Frozen ResNet-18 | Final linear layer | ImageNet weights |
| Fine-tuned ResNet-18 | Last residual stage and final layer | Best checkpoint from the frozen run |

All models receive 224 × 224 RGB images with the same normalization. Training includes horizontal flips and mild brightness changes. Validation uses deterministic preprocessing. Training uses cross-entropy, Adam, batch size 32, and seed 42. The initial learning rate is 0.001 for baseline/frozen and 0.0001 for fine-tuning. Epoch counts are starting settings. Record changes in the paper. Frozen versus fine-tuned also differs in total training time. For a stricter experiment on the effect of unfreezing, give the frozen head an equal number of extra epochs as a control.

Each run writes `config.json`, `history.csv`, and `best.pt`. Checkpoints are selected by validation macro-F1, the mean of the six class F1 scores. Compare the best validation scores across runs and select the final model before examining either test set.

## Data and split decisions

`data/manifest.csv` ships with the project. Each image has a relative path, joint label, crop, condition, physical leaf ID, source and split. Images download locally. The six PlantVillage categories have 6,652 original images. We retained 5,070 with a unique leaf ID matching the published category, and omitted 1,582 whose group identity was uncertain. This affects coverage, particularly for tomato. Describe that selection in the report.

We keep the publisher's train/test assignments for retained leaves, then assign approximately 15% of training leaf groups per class to validation. No retained leaf group spans two splits. To reproduce the manifest from the pinned source metadata, run `python -m src.build_manifest`.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Potato healthy | 104 | 16 | 32 |
| Potato early blight | 712 | 124 | 164 |
| Potato late blight | 668 | 120 | 212 |
| Tomato healthy | 659 | 116 | 224 |
| Tomato early blight | 668 | 116 | 215 |
| Tomato late blight | 636 | 112 | 172 |
| **Total** | **3,447** | **604** | **1,019** |

## Results, error analysis and final figure

Use the checkpoint you selected on validation. These commands illustrate the case where the fine-tuned checkpoint wins. Substitute the winning run folder throughout. `evaluate` defaults to validation and takes `--split test` for held-out PlantVillage results.

```shell
python -m src.evaluate --checkpoint "%USERPROFILE%\leaf-health-runs\finetuned\best.pt" --split test
python -m src.prepare_plantdoc
python -m src.evaluate --checkpoint "%USERPROFILE%\leaf-health-runs\finetuned\best.pt" --manifest data/plantdoc.csv --split external
python -m src.compare "%USERPROFILE%\leaf-health-runs\finetuned\test\per_class.csv" "%USERPROFILE%\leaf-health-runs\finetuned\external\per_class.csv"
```

For PlantDoc, we use its published TEST annotations and four explicit label matches: early and late blight on each crop. The script crops the largest eligible annotated leaf per original photo, chosen before inference. The result contains 35 photos: eight potato early blight, eight potato late blight, nine tomato early blight, and ten tomato late blight. This evaluates classification of a known leaf region. The model can still predict any of its six labels. Inspect the crops and source labels before interpreting the numbers. A small independent sample makes each error count substantially.

| Output | What to use it for |
|---|---|
| `metrics.json` | Joint crop-condition accuracy, crop accuracy, condition accuracy, and macro-F1 over classes present in that set |
| `per_class.csv` | Recall, precision, F1, and sample counts for each label |
| `predictions.csv`, `errors.csv` | Inspect the image path, true label, prediction, and top model score for each example or mistake |
| `confusion.png` | Identify common mix-ups within one dataset |
| `figures/recall_comparison.png` | Compare the same four classes across sources for the paper and video |

To discuss errors, inspect one wrong-crop prediction and one correct-crop/wrong-condition prediction if both occur. Count how many diseased leaves the model labeled healthy. Compare recall on the shared classes across datasets; their headline macro-F1 scores average over different sets of labels. The photo sources also differ in lighting, cropping, background and sample selection, so a performance gap alone cannot identify the cause.

## Try the demo

```shell
python -m src.demo --checkpoint "%USERPROFILE%\leaf-health-runs\quick\best.pt"
```

Choose an image from `data/images/` in the desktop window. Swap in your selected full-data checkpoint for the presentation. On a machine without a graphical desktop, add `--image "path/to/leaf.jpg"` for a text prediction. The window uses Python's Tk support. The softmax score reports the model's preference among six supported classes. An unrelated image can still receive a high score. Limit the demonstration to a supported crop and describe its output as a visual prediction.

## Working as a team on GitHub

The source code, course experiment and data manifests are committed together on main. Open the extracted folder as a local repository in GitHub Desktop and publish it privately. Teammates can clone it after you grant access. The repository tracks code and split metadata. Each teammate prepares their own images and keeps trained checkpoints on their own machine. Record the commit ID and share selected checkpoints with the team separately.

| Teammate | First issue | Start here |
|---|---|---|
| Jasmine | Verify class counts and inspect example leaves across splits | `data/manifest.csv`, `src/build_manifest.py`, `src/prepare_data.py` |
| Henry | Run the baseline, then compare frozen and fine-tuned validation histories | `src/models.py`, `src/train.py` |
| Sophia | Review the confusion matrix, inspect errors, and try the demo | `src/evaluate.py`, `src/compare.py`, `src/demo.py` |

For the 6–8 minute video, Jasmine can introduce the data and split, Henry can explain the three training runs, and Sophia can show the final figure and an error example. Record observed issues and how you handled them for the ethics reflection. Write the 100–150 word abstract after collecting the final metrics. Assign one person to submit and coordinate replies to at least two classmates' questions or comments.

## Sources

- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419. [Paper](https://doi.org/10.3389/fpls.2016.01419) · [PlantVillage data and grouping metadata](https://huggingface.co/datasets/mohanty/PlantVillage)
- Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). PlantDoc: A dataset for visual plant disease detection. *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD*. [Paper](https://doi.org/10.1145/3371158.3371196) · [PlantDoc annotations and images](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset)
