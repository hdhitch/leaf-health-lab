import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .labels import CLASSES


# CSCI 576, Assignment 2c (Modern CNNs): ResidualBlock from the submitted notebook.
class ResidualBlock(nn.Module):
    # Residual block with optional 1x1 skip
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = None
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        identity = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        if self.skip is not None:
            identity = self.skip(identity)
        out = self.relu(out + identity)
        return out


def build_model(name, pretrained=False):
    if name in {"baseline", "course_residual"}:
        # The class notebook used two conv/pool stages for grayscale digits.
        # RGB leaves have three input channels. Pool to 4x4 before classification.
        layers = [
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        ]
        if name == "course_residual":
            # Apply the homework block to the 32-channel, 56x56 leaf feature maps.
            layers.append(ResidualBlock(32, 32))
        layers.extend([nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                       nn.Linear(32 * 4 * 4, len(CLASSES))])
        return nn.Sequential(*layers)
    if name not in {"frozen", "finetuned"}:
        raise ValueError(f"Unknown model: {name}")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    if name == "finetuned":
        model.layer4.requires_grad_(True)
    return model


def set_training_mode(model, name):
    if name in {"baseline", "course_residual"}:
        model.train()
    else:
        # Frozen batch normalization layers must keep their running statistics.
        model.eval()
        model.fc.train()
        if name == "finetuned":
            model.layer4.train()


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["classes"] != CLASSES:
        raise ValueError("Checkpoint class order differs from src/labels.py.")
    model = build_model(state["model"])
    model.load_state_dict(state["weights"])
    return model.eval(), state
