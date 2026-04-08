"""Custom IoU loss
"""

import torch
import torch.nn as nn


class IoULoss(nn.Module):
    """IoU loss for bounding box regression."""

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        """
        Initialize the IoULoss module.

        Args:
            eps: Small value to avoid division by zero.
            reduction: Specifies the reduction to apply to the output:
                       'none' | 'mean' | 'sum'
        """
        super().__init__()
        self.eps = eps

        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(
                f"reduction must be one of ['none', 'mean', 'sum'], got {reduction!r}"
            )
        self.reduction = reduction

    @staticmethod
    def _xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
        """
        Convert [x_center, y_center, width, height] to [xmin, ymin, xmax, ymax].
        """
        x_c, y_c, w, h = boxes.unbind(dim=-1)
        half_w = w / 2.0
        half_h = h / 2.0
        xmin = x_c - half_w
        ymin = y_c - half_h
        xmax = x_c + half_w
        ymax = y_c + half_h
        return torch.stack([xmin, ymin, xmax, ymax], dim=-1)

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """
        Compute IoU loss between predicted and target bounding boxes.

        Args:
            pred_boxes: [B, 4] predicted boxes in (x_center, y_center, width, height) format.
            target_boxes: [B, 4] target boxes in (x_center, y_center, width, height) format.

        Returns:
            IoU loss tensor.
        """
        if pred_boxes.ndim != 2 or pred_boxes.size(-1) != 4:
            raise ValueError(f"pred_boxes must have shape [B, 4], got {tuple(pred_boxes.shape)}")
        if target_boxes.ndim != 2 or target_boxes.size(-1) != 4:
            raise ValueError(f"target_boxes must have shape [B, 4], got {tuple(target_boxes.shape)}")

        pred_xyxy = self._xywh_to_xyxy(pred_boxes)
        target_xyxy = self._xywh_to_xyxy(target_boxes)

        pred_xmin, pred_ymin, pred_xmax, pred_ymax = pred_xyxy.unbind(dim=-1)
        tgt_xmin, tgt_ymin, tgt_xmax, tgt_ymax = target_xyxy.unbind(dim=-1)

        inter_xmin = torch.maximum(pred_xmin, tgt_xmin)
        inter_ymin = torch.maximum(pred_ymin, tgt_ymin)
        inter_xmax = torch.minimum(pred_xmax, tgt_xmax)
        inter_ymax = torch.minimum(pred_ymax, tgt_ymax)

        inter_w = torch.clamp(inter_xmax - inter_xmin, min=0.0)
        inter_h = torch.clamp(inter_ymax - inter_ymin, min=0.0)
        intersection = inter_w * inter_h

        pred_area = torch.clamp(pred_xmax - pred_xmin, min=0.0) * torch.clamp(
            pred_ymax - pred_ymin, min=0.0
        )
        target_area = torch.clamp(tgt_xmax - tgt_xmin, min=0.0) * torch.clamp(
            tgt_ymax - tgt_ymin, min=0.0
        )

        union = pred_area + target_area - intersection
        iou = intersection / (union + self.eps)

        loss = 1.0 - iou

        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return loss.sum()
        return loss.mean()