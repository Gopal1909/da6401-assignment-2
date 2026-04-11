import os
import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout

class MultiTaskPerceptionModel(nn.Module):
    def __init__(
        self,
        num_breeds=37,
        seg_classes=3,
        in_channels=3,
        classifier_path="classifier.pth",
        localizer_path="localizer.pth",
        unet_path="unet.pth"
    ):
        super().__init__()

        # ------------------------
        # Download only if needed
        # ------------------------
        import gdown

        def download_if_needed(file_id, path):
            if not os.path.exists(path):
                print(f"Downloading {path}...")
                gdown.download(id=file_id, output=path, quiet=False)
            else:
                print(f"{path} already exists")

        download_if_needed("1RJi9B8JRw7NRHNnF6HKAAr-v_0TqvZM6", classifier_path)
        download_if_needed("1m3hCVtLOYEGCz4VdFKT5IDmyGIujTDMX", localizer_path)
        download_if_needed("1zKktMSec_mhSkoSSXOaoSVsK3F6dPCkT", unet_path)

        # ------------------------
        # Shared Encoder
        # ------------------------
        self.encoder = VGG11Encoder(in_channels=in_channels)

        # ------------------------
        # Classification Head
        # ------------------------
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            CustomDropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            CustomDropout(0.5),
            nn.Linear(4096, num_breeds)
        )

        # ------------------------
        # Localization Head
        # ------------------------
        self.localizer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            CustomDropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            CustomDropout(0.5),
            nn.Linear(512, 4),
            nn.Sigmoid()
        )

        # ------------------------
        # Segmentation Decoder
        # ------------------------
        self.up1 = nn.ConvTranspose2d(512, 512, 2, 2)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.up4 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.up5 = nn.ConvTranspose2d(128, 64, 2, 2)

        self.dec4 = self._conv_block(256 + 512, 512)
        self.dec3 = self._conv_block(256 + 256, 256)
        self.dec2 = self._conv_block(128 + 128, 128)
        self.dec1 = self._conv_block(64 + 64, 64)

        self.final_conv = nn.Conv2d(64, seg_classes, 1)

        # ------------------------
        # Load weights CORRECTLY
        # ------------------------
        self._load_weights(classifier_path, localizer_path, unet_path)

    def _conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def _load_ckpt(self, path):
        ckpt = torch.load(path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            return ckpt["state_dict"]
        return ckpt

    def _load_weights(self, cls_path, loc_path, seg_path):
        try:
            self.classifier.load_state_dict(self._load_ckpt(cls_path), strict=False)
            print("✅ Classifier loaded")
        except:
            print("⚠️ Classifier load failed")

        try:
            self.localizer.load_state_dict(self._load_ckpt(loc_path), strict=False)
            print("✅ Localizer loaded")
        except:
            print("⚠️ Localizer load failed")

        try:
            self.load_state_dict(self._load_ckpt(seg_path), strict=False)
            print("✅ Segmentation loaded")
        except:
            print("⚠️ Segmentation load failed")

    def forward(self, x):
        bottleneck, feats = self.encoder(x, return_features=True)

        # Classification
        cls_out = self.classifier(bottleneck)

        # Localization (pixel space)
        loc_out = self.localizer(bottleneck) * 224

        # Segmentation
        s = self.up1(bottleneck)
        s = self.up2(s)
        s = torch.cat([s, feats["block4"]], dim=1)
        s = self.dec4(s)

        s = self.up3(s)
        s = torch.cat([s, feats["block3"]], dim=1)
        s = self.dec3(s)

        s = self.up4(s)
        s = torch.cat([s, feats["block2"]], dim=1)
        s = self.dec2(s)

        s = self.up5(s)
        s = torch.cat([s, feats["block1"]], dim=1)
        s = self.dec1(s)

        seg_out = self.final_conv(s)

        return {
            "classification": cls_out,
            "localization": loc_out,
            "segmentation": seg_out,
        }

