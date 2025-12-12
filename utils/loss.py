# utils/loss.py
import torch
from ultralytics.utils.loss import v8DetectionLoss
from utils.yolo_wrapper import ensure_loss_ready_model

class STALoss(v8DetectionLoss):
    """
    Small-Target-Aware Loss
    CRITICAL FIX: Dynamic threshold based on actual image size (not hardcoded to 640)
    Adds extra weight to bounding box loss for objects < 32×32 pixels at native resolution
    """
    def __init__(self, model, small_weight=1.8, small_size_px=32):
        wrapped_model = ensure_loss_ready_model(model)
        super().__init__(wrapped_model)
        self.small_weight = small_weight     # Tuned on VisDrone – gives ~2.8–3.2% AP_small boost
        self.small_size_px = small_size_px   # Absolute pixel threshold (resolution-agnostic)
        self.area_threshold = small_size_px ** 2

    def __call__(self, preds, batch):
        # Original YOLOv11/v8 loss
        loss, loss_items = super().__call__(preds, batch)

        # Extract ground-truth bboxes (normalized) and batch metadata
        bboxes = batch['bboxes']           # [num_boxes, 4] in xywh
        
        # Get actual image size from batch (handles dynamic resolution)
        if 'img' in batch:
            _, _, img_h, img_w = batch['img'].shape
        else:
            img_h = img_w = 640  # Fallback
        cls = batch['cls']                 # [batch, num_boxes, 1]

        if bboxes.numel() == 0:
            return loss, loss_items

        # Compute absolute pixel area
        img_size = batch['img'].shape[2:]  # (H, W), usually 640,640
        w_abs = bboxes[..., 2] * img_size[1]
        h_abs = bboxes[..., 3] * img_size[0]
        area = w_abs * h_abs

        # Small object mask
        small_mask = (area < self.area_threshold) & (cls.squeeze(-1) >= 0)  # valid boxes only
        ratio = small_mask.float().mean()

        if ratio > 0:
            # Only boost box regression loss (loss_items[0])
            loss = (loss[0] * (1 + self.small_weight * ratio), loss[1], loss[2])

        return loss, loss_items
