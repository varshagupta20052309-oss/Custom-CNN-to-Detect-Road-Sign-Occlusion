from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        super().__init__(*layers)


class MultiTaskCNN(nn.Module):
    """CNN with independent traffic-sign and occlusion prediction heads."""

    def __init__(self, num_classes: int = 43) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 192),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.shared = nn.Sequential(nn.Linear(192, 128), nn.ReLU(inplace=True), nn.Dropout(0.35))
        self.classifier = nn.Linear(128, num_classes)
        self.occlusion_detector = nn.Linear(128, 1)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.shared(self.features(images))
        return self.classifier(shared), self.occlusion_detector(shared).squeeze(1)
