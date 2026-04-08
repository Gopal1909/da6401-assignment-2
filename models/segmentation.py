"""Segmentation model
"""

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder


class VGG11UNet(nn.Module):
    """U-Net style segmentation network."""

    def __init__(self, num_classes: int = 3, in_channels: int = 3, dropout_p: float = 0.5):
        super().__init__()

        self.encoder = VGG11Encoder(in_channels=in_channels)

        # Encoder -> bottleneck is [B, 512, 7, 7]

        # Upsampling layers
        self.up1 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)  # 7 -> 14
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)  # 14 -> 28
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)  # 28 -> 56
        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)  # 56 -> 112
        self.up5 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)   # 112 -> 224

        # Decoder blocks after concatenation
        self.dec4 = self._conv_block(256 + 512, 512)   # 28x28, concat with block4
        self.dec3 = self._conv_block(256 + 256, 256)   # 56x56, concat with block3
        self.dec2 = self._conv_block(128 + 128, 128)   # 112x112, concat with block2
        self.dec1 = self._conv_block(64 + 64, 64)      # 224x224, concat with block1

        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def _conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck, feats = self.encoder(x, return_features=True)

        # 7 -> 14
        x = self.up1(bottleneck)

        # 14 -> 28
        x = self.up2(x)
        x = torch.cat([x, feats["block4"]], dim=1)
        x = self.dec4(x)

        # 28 -> 56
        x = self.up3(x)
        x = torch.cat([x, feats["block3"]], dim=1)
        x = self.dec3(x)

        # 56 -> 112
        x = self.up4(x)
        x = torch.cat([x, feats["block2"]], dim=1)
        x = self.dec2(x)

        # 112 -> 224
        x = self.up5(x)
        x = torch.cat([x, feats["block1"]], dim=1)
        x = self.dec1(x)

        x = self.final_conv(x)
        return x