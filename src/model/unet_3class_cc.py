"""Three-class semantic U-Net with connected-component instance reconstruction."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from .semantic import SemanticSegmentationUNet

BACKGROUND_CLASS = 0
INTERIOR_CLASS = 1
BOUNDARY_CLASS = 2

NEIGHBOR_OFFSETS_8: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)

# Consistent RGB palette for semantic classes: Background, Interior, Boundary.
SEMANTIC_PALETTE = np.asarray(
    [
        [0, 0, 0],
        [46, 204, 113],
        [231, 76, 60],
    ],
    dtype=np.uint8,
)


def _validate_positive_int(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _as_label_tensor(labels: torch.Tensor | np.ndarray) -> tuple[torch.Tensor, bool]:
    """Convert 2D/3D/4D integer masks to (N, H, W) int64 without losing 16-bit IDs."""
    was_2d = False
    if isinstance(labels, np.ndarray):
        if labels.dtype == np.bool_ or not np.issubdtype(labels.dtype, np.integer):
            raise TypeError("Instance labels must use an integer dtype.")
        array = labels
        if array.ndim == 2:
            was_2d = True
            array = array[None]
        elif array.ndim == 4 and array.shape[1] == 1:
            array = array[:, 0]
        elif array.ndim != 3:
            raise ValueError("Labels must have shape (H, W), (N, H, W), or (N, 1, H, W).")
        return torch.from_numpy(array.astype(np.int64, copy=False)), was_2d

    if not isinstance(labels, torch.Tensor):
        raise TypeError("Labels must be a NumPy array or PyTorch tensor.")
    if labels.dtype == torch.bool or labels.is_floating_point():
        raise TypeError("Instance labels must use an integer dtype.")
    tensor = labels
    if tensor.ndim == 2:
        was_2d = True
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 4 and tensor.shape[1] == 1:
        tensor = tensor[:, 0]
    elif tensor.ndim != 3:
        raise ValueError("Labels must have shape (H, W), (N, H, W), or (N, 1, H, W).")
    return tensor.to(dtype=torch.int64), was_2d


def build_three_class_targets(
    labels: torch.Tensor | np.ndarray,
    *,
    boundary_radius: int = 1,
) -> torch.Tensor | np.ndarray:
    """Convert instance masks into 3-class semantic targets {0: bg, 1: interior, 2: boundary}.

    A foreground pixel (ID > 0) is marked as boundary if at least one pixel in its
    8-neighborhood has a different positive instance ID. Background-adjacent outer
    contours remain interior. When ``boundary_radius > 1``, the interface band
    expands inward strictly within each touching instance without crossing into
    background or another instance.
    """
    radius = _validate_positive_int(boundary_radius, "boundary_radius", minimum=1)
    was_numpy = isinstance(labels, np.ndarray)
    label_map, was_2d = _as_label_tensor(labels)
    _, height, width = label_map.shape

    foreground = label_map > 0
    boundary = torch.zeros_like(foreground, dtype=torch.bool)

    for dy, dx in NEIGHBOR_OFFSETS_8:
        y_start, y_stop = max(0, -dy), min(height, height - dy)
        x_start, x_stop = max(0, -dx), min(width, width - dx)
        if y_start >= y_stop or x_start >= x_stop:
            continue
        source = label_map[:, y_start:y_stop, x_start:x_stop]
        neighbor = label_map[:, y_start + dy : y_stop + dy, x_start + dx : x_stop + dx]
        interface = (source > 0) & (neighbor > 0) & (source != neighbor)
        boundary[:, y_start:y_stop, x_start:x_stop] |= interface

    for _ in range(radius - 1):
        expanded = boundary.clone()
        for dy, dx in NEIGHBOR_OFFSETS_8:
            y_start, y_stop = max(0, -dy), min(height, height - dy)
            x_start, x_stop = max(0, -dx), min(width, width - dx)
            if y_start >= y_stop or x_start >= x_stop:
                continue
            source = label_map[:, y_start:y_stop, x_start:x_stop]
            neighbor = label_map[
                :, y_start + dy : y_stop + dy, x_start + dx : x_stop + dx
            ]
            neighbor_boundary = boundary[
                :, y_start + dy : y_stop + dy, x_start + dx : x_stop + dx
            ]
            inward = (source > 0) & (source == neighbor) & neighbor_boundary
            expanded[:, y_start:y_stop, x_start:x_stop] |= inward
        boundary = expanded

    targets = torch.zeros_like(label_map, dtype=torch.int64)
    targets[foreground & ~boundary] = INTERIOR_CLASS
    targets[boundary] = BOUNDARY_CLASS
    targets[label_map < 0] = -1

    result = targets[0] if was_2d else targets
    if was_numpy:
        return result.cpu().numpy()
    return result


class ThreeClassSegmentationLoss(nn.Module):
    """Weighted multiclass cross-entropy + multiclass soft Dice loss."""

    def __init__(
        self,
        cross_entropy_weight: float = 1.0,
        dice_weight: float = 1.0,
        class_weights: Sequence[float] = (1.0, 1.0, 1.0),
        *,
        boundary_radius: int = 1,
        targets_are_semantic: bool = False,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if (
            not math.isfinite(cross_entropy_weight)
            or not math.isfinite(dice_weight)
            or cross_entropy_weight < 0
            or dice_weight < 0
        ):
            raise ValueError("Loss weights must be finite and non-negative.")
        if cross_entropy_weight + dice_weight <= 0:
            raise ValueError("At least one loss weight must be positive.")
        if len(class_weights) != 3:
            raise ValueError("class_weights must contain exactly 3 values.")
        parsed_weights = [float(weight) for weight in class_weights]
        if any(not math.isfinite(weight) or weight < 0 for weight in parsed_weights):
            raise ValueError("class_weights must be finite and non-negative.")
        if sum(parsed_weights) <= 0:
            raise ValueError("At least one class weight must be positive.")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        self.cross_entropy_weight = float(cross_entropy_weight)
        self.dice_weight = float(dice_weight)
        self.boundary_radius = _validate_positive_int(
            boundary_radius, "boundary_radius", minimum=1
        )
        self.targets_are_semantic = bool(targets_are_semantic)
        self.epsilon = float(epsilon)
        self.register_buffer(
            "class_weights",
            torch.tensor(parsed_weights, dtype=torch.float32),
        )
        self.last_components: dict[str, float] = {}
        self.epoch_components: dict[str, float] = {}

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute CE + soft Dice from raw 3-class logits and instance or semantic masks."""
        if logits.ndim != 4 or logits.shape[1] != 3:
            raise ValueError("Logits must have shape (N, 3, H, W).")

        if self.targets_are_semantic:
            targets, was_2d = _as_label_tensor(labels)
            if was_2d:
                raise ValueError(
                    "Batched semantic labels must have shape (N, H, W) or (N, 1, H, W)."
                )
            if torch.any((targets < -1) | (targets > BOUNDARY_CLASS)):
                raise ValueError("Semantic targets must contain values in {-1, 0, 1, 2}.")
        else:
            targets = build_three_class_targets(
                labels, boundary_radius=self.boundary_radius
            )
            assert isinstance(targets, torch.Tensor)
            if targets.ndim == 2:
                targets = targets.unsqueeze(0)

        if targets.shape != (logits.shape[0], logits.shape[2], logits.shape[3]):
            raise ValueError("Logits and labels must have matching batch and spatial dimensions.")

        targets = targets.to(device=logits.device, dtype=torch.int64)
        valid = targets >= 0
        if not torch.any(valid):
            zero = logits.sum() * 0.0
            self.last_components = {
                "ce_loss": 0.0,
                "dice_loss": 0.0,
                "loss": 0.0,
                "bg_freq": 0.0,
                "interior_freq": 0.0,
                "boundary_freq": 0.0,
            }
            return zero

        weights = self.class_weights.to(device=logits.device, dtype=torch.float32)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits_fp32 = logits.float()
            ce_loss = F.cross_entropy(
                logits_fp32,
                targets,
                weight=weights,
                ignore_index=-1,
            )
            probs = F.softmax(logits_fp32, dim=1)
            one_hot = (
                F.one_hot(targets.clamp_min(0), num_classes=3)
                .permute(0, 3, 1, 2)
                .to(dtype=torch.float32)
            )
            valid_mask = valid.unsqueeze(1).to(dtype=torch.float32)
            intersection = (probs * one_hot * valid_mask).sum(dim=(0, 2, 3))
            denominator = ((probs + one_hot) * valid_mask).sum(dim=(0, 2, 3))
            dice_per_class = (2.0 * intersection + self.epsilon) / (
                denominator + self.epsilon
            )
            dice_loss = (weights * (1.0 - dice_per_class)).sum() / weights.sum()
            total = (
                self.cross_entropy_weight * ce_loss
                + self.dice_weight * dice_loss
            )

        valid_pixels = float(valid.sum().item())
        class_counts = (one_hot * valid_mask).sum(dim=(0, 2, 3))
        self.last_components = {
            "ce_loss": float(ce_loss.detach()),
            "dice_loss": float(dice_loss.detach()),
            "loss": float(total.detach()),
            "bg_freq": float(class_counts[BACKGROUND_CLASS].item() / valid_pixels),
            "interior_freq": float(class_counts[INTERIOR_CLASS].item() / valid_pixels),
            "boundary_freq": float(class_counts[BOUNDARY_CLASS].item() / valid_pixels),
        }
        return total


def _connectivity_structure(connectivity: int) -> np.ndarray:
    if connectivity not in {4, 8}:
        raise ValueError("connectivity must be either 4 or 8.")
    return ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)


def reconstruct_three_class_instances(
    predictions: torch.Tensor | np.ndarray,
    *,
    connectivity: int = 8,
    min_component_area: int = 0,
    from_logits: bool = True,
) -> np.ndarray:
    """Reconstruct instances via connected components of predicted interior pixels.

    Pixels predicted as background (0) or boundary (2) remain unassigned (0).
    No boundary-pixel reassignment, hole filling, or morphological refinement is performed.
    """
    if isinstance(connectivity, bool) or connectivity not in {4, 8}:
        raise ValueError("connectivity must be either 4 or 8.")
    min_area = _validate_positive_int(
        min_component_area, "min_component_area", minimum=0
    )
    structure = _connectivity_structure(connectivity)

    if isinstance(predictions, torch.Tensor):
        pred_tensor = predictions.detach()
        if pred_tensor.ndim not in {3, 4}:
            raise ValueError("Predictions must have shape (3, H, W) or (N, 3, H, W).")
        class_dim = 0 if pred_tensor.ndim == 3 else 1
        if pred_tensor.shape[class_dim] != 3:
            raise ValueError("Predictions must have exactly 3 class channels.")
        if not torch.isfinite(pred_tensor).all():
            raise ValueError("Predictions must contain only finite values.")
        if from_logits:
            probs = F.softmax(pred_tensor.float(), dim=class_dim)
        else:
            probs = pred_tensor.float()
        predicted_classes = probs.argmax(dim=class_dim).cpu().numpy()
    else:
        pred_array = np.asarray(predictions, dtype=np.float32)
        if pred_array.ndim not in {3, 4}:
            raise ValueError("Predictions must have shape (3, H, W) or (N, 3, H, W).")
        class_axis = 0 if pred_array.ndim == 3 else 1
        if pred_array.shape[class_axis] != 3:
            raise ValueError("Predictions must have exactly 3 class channels.")
        if not np.isfinite(pred_array).all():
            raise ValueError("Predictions must contain only finite values.")
        if from_logits:
            shifted = pred_array - pred_array.max(axis=class_axis, keepdims=True)
            exp_vals = np.exp(shifted)
            probs = exp_vals / exp_vals.sum(axis=class_axis, keepdims=True)
        else:
            probs = pred_array
        predicted_classes = probs.argmax(axis=class_axis)

    single_image = predicted_classes.ndim == 2
    if single_image:
        predicted_classes = predicted_classes[None]

    instance_maps: list[np.ndarray] = []
    for class_map in predicted_classes:
        interior_mask = class_map == INTERIOR_CLASS
        if not np.any(interior_mask):
            instance_maps.append(np.zeros(class_map.shape, dtype=np.int32))
            continue
        labels, _ = ndimage.label(interior_mask, structure=structure)
        labels = labels.astype(np.int32, copy=False)
        if min_area > 0:
            filtered = np.zeros_like(labels)
            next_id = 1
            for comp_id in np.unique(labels):
                if comp_id == 0:
                    continue
                comp_mask = labels == comp_id
                if int(comp_mask.sum()) >= min_area:
                    filtered[comp_mask] = next_id
                    next_id += 1
            labels = filtered
        instance_maps.append(labels)

    if single_image:
        return instance_maps[0]
    return np.stack(instance_maps, axis=0)


class UNet_3Class_CC(SemanticSegmentationUNet):
    """Classical U-Net predicting 3-class logits (background, interior, boundary)."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128, 256, 512),
        *,
        connectivity: int = 8,
        min_component_area: int = 0,
        boundary_radius: int = 1,
    ) -> None:
        super().__init__(in_channels=in_channels, channels=channels)
        _connectivity_structure(connectivity)
        self.output = nn.Conv2d(channels[0], 3, kernel_size=1)
        self.connectivity = int(connectivity)
        self.min_component_area = _validate_positive_int(
            min_component_area, "min_component_area", minimum=0
        )
        self.boundary_radius = _validate_positive_int(
            boundary_radius, "boundary_radius", minimum=1
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return raw class logits of shape (N, 3, H, W)."""
        return super().forward(inputs)

    @torch.no_grad()
    def predict_probabilities(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return softmax class probabilities of shape (N, 3, H, W)."""
        return F.softmax(self.forward(inputs), dim=1)

    @torch.no_grad()
    def reconstruct_instances(
        self, predictions: torch.Tensor | np.ndarray
    ) -> np.ndarray:
        """Reconstruct connected-component instances from 3-class logits."""
        return reconstruct_three_class_instances(
            predictions,
            connectivity=self.connectivity,
            min_component_area=self.min_component_area,
            from_logits=True,
        )


ThreeClassConnectedComponentsUNet = UNet_3Class_CC


def eval_three_class_epoch(
    model: UNet_3Class_CC,
    device: torch.device,
    eval_loader: Any,
    loss_fn: ThreeClassSegmentationLoss,
    *,
    amp: bool = False,
    progress_description: str = "Validation",
    boundary_radius: int | None = None,
) -> dict[str, float]:
    """Evaluate semantic, boundary, instance, and pixel-coverage metrics."""
    from .eval import InstanceSegmentationMetrics

    model.eval()
    effective_radius = (
        boundary_radius
        if boundary_radius is not None
        else getattr(loss_fn, "boundary_radius", 1)
    )
    losses: list[float] = []
    ce_losses: list[float] = []
    dice_losses: list[float] = []

    class_tp = np.zeros(3, dtype=np.int64)
    class_fp = np.zeros(3, dtype=np.int64)
    class_fn = np.zeros(3, dtype=np.int64)
    target_class_counts = np.zeros(3, dtype=np.int64)
    correct_pixels = 0
    total_valid_pixels = 0

    pred_instance_pixels = 0
    gt_foreground_pixels = 0
    pred_on_gt_foreground = 0
    gt_interior_pixels = 0
    pred_on_gt_interior = 0
    gt_boundary_pixels = 0
    pred_on_gt_boundary = 0

    instance_metrics = InstanceSegmentationMetrics()
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc=progress_description, leave=False):
            if len(batch) == 3:
                images, labels, _ = batch
            elif len(batch) == 2:
                images, labels = batch
            else:
                raise ValueError(
                    "Evaluation batch must contain images, labels, and optional lengths."
                )
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = loss_fn(logits, labels)
            losses.append(float(loss.detach()))
            components = getattr(loss_fn, "last_components", {})
            if "ce_loss" in components:
                ce_losses.append(float(components["ce_loss"]))
            if "dice_loss" in components:
                dice_losses.append(float(components["dice_loss"]))

            semantic_targets = build_three_class_targets(
                labels, boundary_radius=effective_radius
            )
            assert isinstance(semantic_targets, torch.Tensor)
            semantic_targets = semantic_targets.to(device=labels.device)
            probs = F.softmax(logits.float(), dim=1)
            predicted_classes = probs.argmax(dim=1)
            valid = semantic_targets >= 0

            correct_pixels += int(((predicted_classes == semantic_targets) & valid).sum())
            total_valid_pixels += int(valid.sum())

            for cls_id in range(3):
                pred_cls = (predicted_classes == cls_id) & valid
                gt_cls = (semantic_targets == cls_id) & valid
                class_tp[cls_id] += int((pred_cls & gt_cls).sum())
                class_fp[cls_id] += int((pred_cls & ~gt_cls).sum())
                class_fn[cls_id] += int((~pred_cls & gt_cls).sum())
                target_class_counts[cls_id] += int(gt_cls.sum())

            instance_maps = model.reconstruct_instances(logits)
            if instance_maps.ndim == 2:
                instance_maps = instance_maps[None]
            instance_tensor = torch.as_tensor(instance_maps, device=labels.device)
            instance_metrics.update({"instance_map": instance_tensor}, labels)

            gt_instances = labels[:, 0] if labels.ndim == 4 else labels
            pred_fg = (instance_tensor > 0) & valid
            gt_fg = (gt_instances > 0) & valid
            gt_int = (semantic_targets == INTERIOR_CLASS) & valid
            gt_bnd = (semantic_targets == BOUNDARY_CLASS) & valid

            pred_instance_pixels += int(pred_fg.sum())
            gt_foreground_pixels += int(gt_fg.sum())
            pred_on_gt_foreground += int((pred_fg & gt_fg).sum())
            gt_interior_pixels += int(gt_int.sum())
            pred_on_gt_interior += int((pred_fg & gt_int).sum())
            gt_boundary_pixels += int(gt_bnd.sum())
            pred_on_gt_boundary += int((pred_fg & gt_bnd).sum())

    epsilon = 1e-8
    class_names = ("bg", "interior", "boundary")
    result: dict[str, float] = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "ce_loss": float(np.mean(ce_losses)) if ce_losses else 0.0,
        "dice_loss": float(np.mean(dice_losses)) if dice_losses else 0.0,
        "pixel_accuracy": correct_pixels / max(1, total_valid_pixels),
    }

    dices: list[float] = []
    ious: list[float] = []
    for cls_id, cls_name in enumerate(class_names):
        tp = int(class_tp[cls_id])
        fp = int(class_fp[cls_id])
        fn = int(class_fn[cls_id])
        precision = tp / (tp + fp + epsilon) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn + epsilon) if (tp + fn) > 0 else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn + epsilon) if (2 * tp + fp + fn) > 0 else 0.0
        iou = tp / (tp + fp + fn + epsilon) if (tp + fp + fn) > 0 else 0.0
        result[f"{cls_name}_precision"] = precision
        result[f"{cls_name}_recall"] = recall
        result[f"{cls_name}_dice"] = dice
        result[f"{cls_name}_iou"] = iou
        result[f"{cls_name}_freq"] = (
            int(target_class_counts[cls_id]) / max(1, total_valid_pixels)
        )
        dices.append(dice)
        ious.append(iou)

    result["boundary_f1"] = result["boundary_dice"]
    result["macro_dice"] = float(np.mean(dices))
    result["macro_iou"] = float(np.mean(ious))

    object_metrics = instance_metrics.compute()
    for name in (
        "precision",
        "recall",
        "accuracy",
        "f1",
        "ap50",
        "ap75",
        "ap50_95",
        "average_precision",
        "aji",
        "pq",
        "boundary_f1",
        "foreground_dice",
        "foreground_iou",
    ):
        result[f"object_{name}"] = float(object_metrics[name])

    if gt_foreground_pixels > 0:
        result["pixel_coverage"] = pred_instance_pixels / gt_foreground_pixels
        assigned_fraction = pred_on_gt_foreground / gt_foreground_pixels
        result["gt_foreground_assigned_fraction"] = assigned_fraction
        result["gt_foreground_unassigned_fraction"] = 1.0 - assigned_fraction
    else:
        result["pixel_coverage"] = 0.0
        result["gt_foreground_assigned_fraction"] = 0.0
        result["gt_foreground_unassigned_fraction"] = 0.0

    result["gt_interior_coverage"] = (
        pred_on_gt_interior / gt_interior_pixels if gt_interior_pixels > 0 else 0.0
    )
    result["gt_boundary_coverage"] = (
        pred_on_gt_boundary / gt_boundary_pixels if gt_boundary_pixels > 0 else 0.0
    )
    return result


def _instance_color_map(instance_map: np.ndarray) -> np.ndarray:
    """Map positive instance IDs deterministically to distinct RGB colors."""
    rgb = np.zeros((*instance_map.shape, 3), dtype=np.uint8)
    for instance_id in np.unique(instance_map):
        if instance_id <= 0:
            continue
        rng = np.random.default_rng(seed=int(instance_id) * 977 + 17)
        color = rng.integers(50, 255, size=3, dtype=np.uint8)
        rgb[instance_map == instance_id] = color
    return rgb


def _image_to_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize a 2D or CHW/HWC image array to uint8 RGB."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] in {1, 3}:
        array = np.moveaxis(array, 0, -1)
    if array.ndim == 2:
        array = array[..., None]
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    low, high = float(np.min(array)), float(np.max(array))
    if high > low:
        scaled = (array - low) / (high - low) * 255.0
    else:
        scaled = np.zeros_like(array)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def render_three_class_panel(
    image: np.ndarray,
    gt_instances: np.ndarray,
    gt_semantic: np.ndarray,
    pred_semantic: np.ndarray,
    pred_instances: np.ndarray,
) -> Image.Image:
    """Create the 7-panel visualization required by the specification."""
    orig_rgb = _image_to_rgb(image)
    gt_inst_rgb = _instance_color_map(gt_instances)
    gt_sem_rgb = SEMANTIC_PALETTE[np.clip(gt_semantic, 0, 2)]
    pred_sem_rgb = SEMANTIC_PALETTE[np.clip(pred_semantic, 0, 2)]
    pred_int_mask = (pred_semantic == INTERIOR_CLASS).astype(np.uint8) * 255
    pred_int_rgb = np.repeat(pred_int_mask[..., None], 3, axis=-1)
    pred_inst_rgb = _instance_color_map(pred_instances)

    overlay = orig_rgb.astype(np.float32).copy()
    fg = pred_instances > 0
    overlay[fg] = 0.55 * orig_rgb[fg] + 0.45 * pred_inst_rgb[fg]
    overlay_rgb = np.clip(overlay, 0, 255).astype(np.uint8)

    panels = [
        ("1. Original", orig_rgb),
        ("2. GT Instances", gt_inst_rgb),
        ("3. GT 3-Class", gt_sem_rgb),
        ("4. Pred 3-Class", pred_sem_rgb),
        ("5. Pred Interior", pred_int_rgb),
        ("6. CC Instances", pred_inst_rgb),
        ("7. Overlay", overlay_rgb),
    ]
    height, width = orig_rgb.shape[:2]
    header_height = 24
    gap = 4
    canvas_width = len(panels) * width + (len(panels) - 1) * gap
    canvas = Image.new("RGB", (canvas_width, height + header_height), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, panel_rgb) in enumerate(panels):
        x_offset = idx * (width + gap)
        draw.text((x_offset + 4, 4), title, fill=(240, 240, 240))
        canvas.paste(Image.fromarray(panel_rgb), (x_offset, header_height))
    return canvas


def save_three_class_visualizations(
    model: UNet_3Class_CC,
    device: torch.device,
    data_loader: Any,
    output_dir: str | Path,
    *,
    max_samples: int = 8,
    image_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Save 7-panel visualization PNGs and diagnostic metadata for a split."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.eval()
    saved_records: list[dict[str, Any]] = []
    sample_index = 0
    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 3:
                images, labels, _ = batch
            else:
                images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            pred_semantic_batch = F.softmax(logits, dim=1).argmax(dim=1).cpu().numpy()
            pred_inst_batch = model.reconstruct_instances(logits)
            if pred_inst_batch.ndim == 2:
                pred_inst_batch = pred_inst_batch[None]
            gt_inst_batch = (labels[:, 0] if labels.ndim == 4 else labels).cpu().numpy()
            gt_sem_batch = build_three_class_targets(
                gt_inst_batch, boundary_radius=model.boundary_radius
            )
            images_np = images.cpu().numpy()

            for b in range(images_np.shape[0]):
                if sample_index >= max_samples:
                    break
                name = (
                    image_names[sample_index]
                    if image_names and sample_index < len(image_names)
                    else f"sample_{sample_index:04d}"
                )
                stem = Path(name).stem
                panel = render_three_class_panel(
                    images_np[b],
                    gt_inst_batch[b],
                    gt_sem_batch[b],
                    pred_semantic_batch[b],
                    pred_inst_batch[b],
                )
                file_path = out_path / f"{sample_index:04d}_{stem}.png"
                panel.save(file_path)

                gt_count = int(np.unique(gt_inst_batch[b][gt_inst_batch[b] > 0]).size)
                pred_count = int(np.unique(pred_inst_batch[b][pred_inst_batch[b] > 0]).size)
                gt_fg = int(np.count_nonzero(gt_inst_batch[b] > 0))
                pred_fg = int(np.count_nonzero(pred_inst_batch[b] > 0))
                saved_records.append(
                    {
                        "index": sample_index,
                        "image_id": name,
                        "path": str(file_path),
                        "gt_instances": gt_count,
                        "pred_instances": pred_count,
                        "has_touching_cells": bool(np.any(gt_sem_batch[b] == BOUNDARY_CLASS)),
                        "pixel_coverage": pred_fg / max(1, gt_fg),
                        "fragmentation_candidate": pred_count > gt_count,
                    }
                )
                sample_index += 1
            if sample_index >= max_samples:
                break

    (out_path / "metadata.json").write_text(
        json.dumps(saved_records, indent=2), encoding="utf-8"
    )
    return saved_records


def profile_model(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 1, 512, 512),
    device: torch.device | None = None,
    warmup: int = 2,
    runs: int = 5,
) -> dict[str, float]:
    """Measure parameter count, forward inference latency, and CUDA peak memory."""
    target_device = device or next(model.parameters()).device
    model.eval()
    sample = torch.randn(*input_shape, device=target_device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        started = time.perf_counter()
        for _ in range(runs):
            _ = model(sample)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        elapsed_ms = (time.perf_counter() - started) * 1000.0 / max(1, runs)
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(target_device) / (1024 ** 2))
        if target_device.type == "cuda"
        else 0.0
    )
    return {
        "total_parameters": float(total_params),
        "trainable_parameters": float(trainable_params),
        "inference_ms_per_batch": float(elapsed_ms),
        "peak_memory_mb": peak_mem_mb,
    }
