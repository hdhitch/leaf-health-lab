# Does a homework residual block improve leaf classification?

This branch adds one model option, `course_residual`. It starts with the project's two convolution/pooling stages. Before the final 4 × 4 pooling operation, two additional convolutions process the 32-channel feature map and add their output back to their input. A ReLU follows that addition. Each image still produces six class scores.

## Where the code came from

| Course source | Reuse in this project |
|---|---|
| CSCI 576, Assignment 2c, Modern CNNs (CIFAR-10), `ResidualBlock` | The class definition in `src/models.py` is copied verbatim from Henry's submitted coursework. The project constructs one `ResidualBlock(32, 32)` after the baseline's second pooling layer. The original CIFAR-10 classifier used two residual blocks and a 10-class head. |
| Assignment 2c, “Feature map probe” | `src/feature_maps.py` adapts the homework's three-channel activation composites and per-tile normalization. The new script reads a saved leaf checkpoint and a single RGB leaf image. |
| Assignment 2c, parameter-count comparison | The original baseline has 8,166 trainable parameters. The new model has 26,662. Both start from random weights. |

The comparison measures the effect of adding this whole residual block. Both model depth and parameter count increase. To isolate the skip connection later, compare against the same two convolutions with the skip addition disabled.

## Run the experiment

Use the same environment and full-data manifest as the original baseline. The existing setup chooses a checkpoint by validation macro-F1. The planned comparison uses seed 42, 224 × 224 RGB inputs, batch size 32, learning rate 0.001, Adam, the existing augmentation and eight epochs. Run from the repo root in Anaconda Prompt:

```bat
python -m src.train --model course_residual --epochs 8
python -m src.evaluate --checkpoint "%USERPROFILE%\leaf-health-runs\course_residual\best.pt"
start "" "%USERPROFILE%\leaf-health-runs\course_residual\val\confusion.png"
```

Use a new output directory if repeating the experiment. Compare the saved best checkpoints using the same 604 validation photos.

| Validation measure | Henry's baseline reference | Where to get the new result |
|---|---:|---|
| Macro-F1 | 0.811 | `val/metrics.json` |
| Exact six-class accuracy | 488/604 (80.8%) | `val/metrics.json` |
| True tomato early blight predicted as tomato late blight | 22/116 | `val/confusion.png` |
| True tomato late blight predicted as tomato early blight | 25/112 | `val/confusion.png` |

A model could reduce those 47 mix-ups by calling diseased leaves healthy. Check the entire rows, class recall, and overall macro-F1. Reserve the internal test and external PlantDoc results for your final model selection protocol.

## Use the homework feature maps for error analysis

Choose one validation image path from `"%USERPROFILE%\leaf-health-runs\baseline\val\errors.csv"`, preferably a tomato early/late blight mix-up. Replace `PATH_FROM_CSV` below with that path and use the same image for both checkpoints:

```bat
python -m src.feature_maps --checkpoint "%USERPROFILE%\leaf-health-runs\baseline\best.pt" --image "PATH_FROM_CSV" --out "%USERPROFILE%\leaf-health-runs\baseline\val\feature_maps.png"
python -m src.feature_maps --checkpoint "%USERPROFILE%\leaf-health-runs\course_residual\best.pt" --image "PATH_FROM_CSV" --out "%USERPROFILE%\leaf-health-runs\course_residual\val\feature_maps.png"
```

Each tile displays three feature channels together. Inspect where activations appear on the leaf and in the background. The colors stand for channel responses. Each tile has its own scale, and independently trained networks may learn different filters in the same channel positions. Treat these images as exploratory observations about activations. They do not establish which pixels caused the final prediction.
