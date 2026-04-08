"""Dataset loader for Oxford-IIIT Pet multi-task learning.

It returns:
    image_tensor, class_label, bbox_tensor, mask_tensor

Expected outputs:
- image_tensor: FloatTensor [3, H, W]
- class_label: LongTensor scalar in [0, 36]
- bbox_tensor: FloatTensor [4] as [x_center, y_center, width, height] normalized to [0, 1]
- mask_tensor: LongTensor [H, W] with classes mapped to {0, 1, 2}
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

import torch
from torch import Tensor
from torch.utils.data import Dataset


class OxfordIIITPetDataset(Dataset):
    """Oxford-IIIT Pet multi-task dataset loader.

    Parameters
    ----------
    root:
        Path to the dataset folder that contains ``images`` and ``annotations``.
    split:
        One of ``"train"``, ``"val"``, ``"trainval"`` or ``"test"``.
        The official files in ``annotations`` are typically ``trainval.txt`` and ``test.txt``.
    image_size:
        Images and masks are resized to this square size for batching.
    transform:
        Optional callable applied to the PIL image after resizing.
    return_name:
        If True, also returns the image stem for debugging/visualization.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "trainval",
        image_size: int = 224,
        transform: Optional[Callable] = None,
        return_name: bool = False,
    ) -> None:
        self.root = Path(root)
        self.image_size = int(image_size)
        self.transform = transform
        self.return_name = return_name

        self.images_dir = self.root / "images"
        self.annotations_dir = self.root / "annotations"
        self.trimaps_dir = self.annotations_dir / "trimaps"
        self.xmls_dir = self.annotations_dir / "xmls"

        split = split.lower().strip()
        if split not in {"train", "val", "trainval", "test"}:
            raise ValueError(
                f"split must be one of train/val/trainval/test, got {split!r}"
            )
        self.split = split

        # The official dataset provides trainval.txt and test.txt.
        # We read trainval by default, and later you can create train/val subsets
        # using a random split in your training script.
        if split in {"train", "val", "trainval"}:
            split_file = self.annotations_dir / "trainval.txt"
        else:
            split_file = self.annotations_dir / "test.txt"

        if not split_file.exists():
            raise FileNotFoundError(f"Could not find split file: {split_file}")

        # Each line usually looks like:
        #   Abyssinian_1 1 1 1
        # First token = image id, second token = breed label (1-based)
        self.samples = []
        with split_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                image_id = parts[0]
                class_id = int(parts[1])
                self.samples.append((image_id, class_id))

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in {split_file}")

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_image(path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    @staticmethod
    def _load_mask(path: Path) -> Image.Image:
        # Trimaps are grayscale label images.
        return Image.open(path)

    @staticmethod
    def _parse_bbox_from_xml(xml_path: Path) -> Tuple[int, int, int, int]:
        """Return bbox as (xmin, ymin, xmax, ymax) in pixel coordinates."""
        tree = ET.parse(xml_path)
        root = tree.getroot()

        xmin = int(float(root.findtext(".//bndbox/xmin")))
        ymin = int(float(root.findtext(".//bndbox/ymin")))
        xmax = int(float(root.findtext(".//bndbox/xmax")))
        ymax = int(float(root.findtext(".//bndbox/ymax")))
        return xmin, ymin, xmax, ymax

    @staticmethod
    def _bbox_to_xywh_normalized(
        xmin: int,
        ymin: int,
        xmax: int,
        ymax: int,
        width: int,
        height: int,
    ) -> Tensor:
        """Convert bbox to normalized [x_center, y_center, w, h]."""
        x_center = (xmin + xmax) / 2.0
        y_center = (ymin + ymax) / 2.0
        box_w = xmax - xmin
        box_h = ymax - ymin

        bbox = torch.tensor(
            [
                x_center / width,
                y_center / height,
                box_w / width,
                box_h / height,
            ],
            dtype=torch.float32,
        )
        return bbox.clamp_(0.0, 1.0)

    def __getitem__(self, idx: int):
        image_id, class_id_1based = self.samples[idx]

        image_path = self.images_dir / f"{image_id}.jpg"
        mask_path = self.trimaps_dir / f"{image_id}.png"
        xml_path = self.xmls_dir / f"{image_id}.xml"

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        if not xml_path.exists():
            # Skip this sample by picking another index
            return self.__getitem__((idx + 1) % len(self))

        image = self._load_image(image_path)
        mask = self._load_mask(mask_path)

        # Original image size before resizing.
        orig_w, orig_h = image.size

        xmin, ymin, xmax, ymax = self._parse_bbox_from_xml(xml_path)
        bbox = self._bbox_to_xywh_normalized(xmin, ymin, xmax, ymax, orig_w, orig_h)

        # Resize image and mask to a fixed square size.
        # Image uses bilinear interpolation; mask uses nearest-neighbor so labels stay intact.
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        # Convert image to tensor in [0, 1].
        image_np = np.array(image, dtype=np.float32) / 255.0
        image_np = np.transpose(image_np, (2, 0, 1))  # HWC -> CHW
        image_tensor = torch.from_numpy(image_np).float()

        # Optional image transform, applied after resize and before tensor return.
        if self.transform is not None:
            # If your transform expects a PIL image, you can apply it here instead.
            # This skeleton keeps the default path simple.
            image_tensor = self.transform(image_tensor)

        # Convert mask labels from {1,2,3} -> {0,1,2}
        mask_np = np.array(mask, dtype=np.int64) - 1
        mask_tensor = torch.from_numpy(mask_np).long()

        # Convert class label from 1-based to 0-based for CrossEntropyLoss.
        class_label = torch.tensor(class_id_1based - 1, dtype=torch.long)

        if self.return_name:
            return image_tensor, class_label, bbox, mask_tensor, image_id
        return image_tensor, class_label, bbox, mask_tensor
