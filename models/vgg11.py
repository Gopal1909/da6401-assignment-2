"""VGG11 encoder
"""

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn


class VGG11Encoder(nn.Module):
    """VGG11-style encoder with optional intermediate feature returns.
    """
    
    def _conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def __init__(self, in_channels: int = 3):
        """Initialize the VGG11Encoder model."""
        super().__init__()
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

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

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Forward pass.

        Args:
            x: input image tensor [B, 3, H, W].
            return_features: if True, also return skip maps for U-Net decoder.

        Returns:
            - if return_features=False: bottleneck feature tensor.
            - if return_features=True: (bottleneck, feature_dict).
        """
        # TODO: Implement forward pass.
        features = {}

        # Block 1
        x = self.block1(x)
        features["block1"] = x
        x = self.pool(x)

        # Block 2
        x = self.block2(x)
        features["block2"] = x
        x = self.pool(x)

        # Block 3
        x = self.block3(x)
        features["block3"] = x
        x = self.pool(x)

        # Block 4
        x = self.block4(x)
        features["block4"] = x
        x = self.pool(x)

        # Block 5
        x = self.block5(x)
        x = self.pool(x)

        # x is bottleneck: [B, 512, 7, 7]

        if return_features:
            return x, features

        return x