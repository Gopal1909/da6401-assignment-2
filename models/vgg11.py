"""VGG11 encoder
"""

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn


class VGG11Encoder(nn.Module):
    """VGG11-style encoder with optional intermediate feature returns."""

    def __init__(self, in_channels: int = 3, use_bn=True):
        super().__init__()
        self.use_bn = use_bn

        self.pool1 = nn.MaxPool2d(2,2)
        self.pool2 = nn.MaxPool2d(2,2)
        self.pool3 = nn.MaxPool2d(2,2)
        self.pool4 = nn.MaxPool2d(2,2)
        self.pool5 = nn.MaxPool2d(2,2)

        # Block 1
        self.block1 = self._conv_block(in_channels, 64)

        # Block 2
        self.block2 = self._conv_block(64, 128)

        # Block 3
        self.block3 = nn.Sequential(
            self._conv_block(128, 256),
            self._conv_block(256, 256)
        )

        # Block 4
        self.block4 = nn.Sequential(
            self._conv_block(256, 512),
            self._conv_block(512, 512)
        )

        # Block 5
        self.block5 = nn.Sequential(
            self._conv_block(512, 512),
            self._conv_block(512, 512)
        )

    def _conv_block(self, in_c, out_c):
        layers = [nn.Conv2d(in_c, out_c, 3, padding=1)]

        if self.use_bn:
            layers.append(nn.BatchNorm2d(out_c))

        layers.append(nn.ReLU(inplace=True))

        return nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:

        features = {}

        # Block 1
        x = self.block1(x)
        features["block1"] = x
        x = self.pool1(x)

        # Block 2
        x = self.block2(x)
        features["block2"] = x
        x = self.pool2(x)

        # Block 3
        x = self.block3(x)
        features["block3"] = x
        x = self.pool3(x)

        # Block 4
        x = self.block4(x)
        features["block4"] = x
        x = self.pool4(x)

        # Block 5 (IMPORTANT FIX)
        x = self.block5(x)
        features["block5"] = x   # ✅ ADDED (for Q2.4 visualization)
        x = self.pool5(x)

        # Final output: [B, 512, 7, 7]

        if return_features:
            return x, features

        return x