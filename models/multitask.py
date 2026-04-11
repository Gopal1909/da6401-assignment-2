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

        download_if_needed("1whZVNxes57RsI1rDKqlKUvPlx3TE0r-4", classifier_path) #https://drive.google.com/file/d/1whZVNxes57RsI1rDKqlKUvPlx3TE0r-4/view?usp=sharing
        download_if_needed("1C1cpBEeVeaSDfX191ux9oZgooffCCTyx", localizer_path) #https://drive.google.com/file/d/1C1cpBEeVeaSDfX191ux9oZgooffCCTyx/view?usp=drive_link
        download_if_needed("1P26RcLekzNN1ceOe4WwsAm-ZY8kDIduM", unet_path) #https://drive.google.com/file/d/1P26RcLekzNN1ceOe4WwsAm-ZY8kDIduM/view?usp=sharing

        # ------------------------
        # Shared Encoder
        # ------------------------
        self.encoder = VGG11Encoder(in_channels=in_channels)
        self.loc_encoder = VGG11Encoder(in_channels=in_channels) # dedicated for localization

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
        # Load weights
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
        # ---- Classifier ----
        # classifier.pth was saved from VGG11Classifier which has:
        #   encoder.*      -> shared encoder weights
        #   classifier.*   -> classification head weights
        #   flatten.*      -> (ignored)
        try:
            ckpt = self._load_ckpt(cls_path)

            # Extract encoder weights from classifier checkpoint
            encoder_state = {
                k[len("encoder."):]: v
                for k, v in ckpt.items()
                if k.startswith("encoder.")
            }
            if encoder_state:
                missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
                print(f"✅ Encoder loaded from classifier.pth | missing={len(missing)}, unexpected={len(unexpected)}")
            else:
                print("⚠️ No encoder.* keys found in classifier.pth")

            # Extract classifier head weights.
            # VGG11Classifier saves Linear layers as classifier.0, classifier.3, classifier.6
            # But self.classifier here has Flatten at index 0, so Linears are at 1, 4, 7.
            # We remap: saved index -> saved index + 1
            cls_head_state = {}
            for k, v in ckpt.items():
                if not k.startswith("classifier."):
                    continue
                # k looks like "classifier.0.weight", "classifier.3.bias", etc.
                rest = k[len("classifier."):]          # e.g. "0.weight"
                parts = rest.split(".", 1)             # ["0", "weight"]
                old_idx = int(parts[0])
                new_idx = old_idx + 1                  # shift by 1 to account for Flatten
                new_key = f"{new_idx}.{parts[1]}"
                cls_head_state[new_key] = v

            if cls_head_state:
                missing, unexpected = self.classifier.load_state_dict(cls_head_state, strict=False)
                print(f"✅ Classifier head loaded | missing={len(missing)}, unexpected={len(unexpected)}")
            else:
                missing, unexpected = self.classifier.load_state_dict(ckpt, strict=False)
                print(f"✅ Classifier head loaded (direct) | missing={len(missing)}, unexpected={len(unexpected)}")

        except Exception as e:
            print(f"⚠️ Classifier load failed: {e}")

        # ---- Localizer ----
        # localizer.pth has: encoder.* and regressor.*
        # Load encoder into dedicated loc_encoder, regressor into self.localizer
        try:
            ckpt = self._load_ckpt(loc_path)

            # Load localizer's own encoder into dedicated loc_encoder
            loc_enc_state = {
                k[len("encoder."):]: v
                for k, v in ckpt.items()
                if k.startswith("encoder.")
            }
            if loc_enc_state:
                missing, unexpected = self.loc_encoder.load_state_dict(loc_enc_state, strict=False)
                print(f"✅ Localizer encoder loaded | missing={len(missing)}, unexpected={len(unexpected)}")
            # Load localizer head (regressor.* -> self.localizer, no index shift needed)
            loc_head_state = {
                k[len("regressor."):]: v
                for k, v in ckpt.items()
                if k.startswith("regressor.")
            }
            if loc_head_state:
                missing, unexpected = self.localizer.load_state_dict(loc_head_state, strict=False)
                print(f"✅ Localizer head loaded | missing={len(missing)}, unexpected={len(unexpected)}")

        except Exception as e:
            print(f"⚠️ Localizer load failed: {e}")

        # ---- Segmentation ----
        # unet.pth was saved from VGG11UNet which has the full model state.
        # We load it into self (MultiTaskPerceptionModel) with strict=False so
        # only matching keys (up1-5, dec1-4, final_conv, encoder) get loaded.
        try:
            ckpt = self._load_ckpt(seg_path)
            
            # Exclude encoder keys — we already loaded the best encoder from classifier.pth
            seg_only = {
                k: v for k, v in ckpt.items()
                if not k.startswith("encoder.")
            }
            
            missing, unexpected = self.load_state_dict(seg_only, strict=False)
            print(f"✅ Segmentation loaded | missing={len(missing)}, unexpected={len(unexpected)}")
        except Exception as e:
            print(f"⚠️ Segmentation load failed: {e}")

    def forward(self, x):
        bottleneck, feats = self.encoder(x, return_features=True)
        loc_bottleneck = self.loc_encoder(x)

        # Classification
        cls_out = self.classifier(bottleneck)

        # Localization — model outputs normalized [0,1], scale to pixel space
        loc_out = self.localizer(loc_bottleneck) * 224

        # Segmentation (U-Net decoder with skip connections)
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