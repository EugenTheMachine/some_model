"""Standard 3-class U-Net v2 with eroded border layers, focal loss, and weighted Dice."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

try:
    from ..dataset.utils import build_unet_v2_targets
except ImportError:
    from dataset.utils import build_unet_v2_targets

from .semantic import SemanticSegmentationUNet

BACKGROUND_CLASS = 0
INTERIOR_CLASS = 1
BORDER_CLASS = 2

# Consistent RGB palette for semantic classes: Background, Interior, Border.
SEMANTIC_PALETTE = np.asarray(
    [
        [0, 0, 0],
        [46, 204, 113],
        [231, 76, 60],
    ],
    dtype=np.uint8,
)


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


class UNetV2(SemanticSegmentationUNet):
    """Standard encoder-decoder U-Net emitting 3-class logits (bg, interior, border)."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128, 256, 512),
        num_classes: int = 3,
    ) -> None:
        if num_classes != 3:
            raise ValueError("UNetV2 requires num_classes == 3.")
        super().__init__(in_channels=in_channels, channels=channels)
        self.output = nn.Conv2d(channels[0], num_classes, kernel_size=1)
        self.num_classes = num_classes

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return 3-class logits of shape (B, 3, H, W) from (B, H, W) or (B, C, H, W)."""
        if inputs.ndim == 3:
            if self.input_channels != 1:
                raise ValueError(
                    f"3D (B, H, W) input requires in_channels=1, got {self.input_channels}."
                )
            inputs = inputs.unsqueeze(1)
        elif inputs.ndim != 4:
            raise ValueError(
                "UNetV2 input must have shape (B, H, W) or (B, C, H, W)."
            )
        return super().forward(inputs)

    @torch.no_grad()
    def predict_probabilities(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply class-dimension softmax to produce probabilities of shape (B, 3, H, W)."""
        return F.softmax(self.forward(inputs), dim=1)

    @torch.no_grad()
    def predict_classes(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return argmax semantic class IDs of shape (B, H, W) in {0, 1, 2}."""
        return self.predict_probabilities(inputs).argmax(dim=1)


class UNetV2Loss(nn.Module):
    """Spatially weighted multiclass focal loss + interior/border soft Dice loss."""

    def __init__(
        self,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        gamma: float = 2.0,
        alpha: float | Sequence[float] | None = None,
        class_weights: Sequence[float] | np.ndarray | None = None,
        border_layer_weights: Sequence[float] = (1.0, 0.85),
        border_thickness: int | None = None,
        *,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        for name, value in (
            ("focal_weight", focal_weight),
            ("dice_weight", dice_weight),
            ("gamma", gamma),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if focal_weight + dice_weight <= 0:
            raise ValueError("focal_weight + dice_weight must be positive.")
        if not border_layer_weights:
            raise ValueError("border_layer_weights must not be empty.")
        effective_thickness = (
            len(border_layer_weights) if border_thickness is None else int(border_thickness)
        )
        if effective_thickness < 1:
            raise ValueError("border_thickness must be a positive integer.")
        if len(border_layer_weights) != effective_thickness:
            raise ValueError(
                f"border_layer_weights must contain {effective_thickness} values."
            )
        parsed_weights = [float(weight) for weight in border_layer_weights]
        if any(not math.isfinite(weight) or weight < 0 for weight in parsed_weights):
            raise ValueError("border_layer_weights must be finite and non-negative.")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")

        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.gamma = float(gamma)
        self.border_thickness = effective_thickness
        self.epsilon = float(epsilon)
        self.alpha_scalar: float | None = None
        alpha_tensor: torch.Tensor | None = None
        if alpha is not None:
            if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
                alpha_val = float(alpha)
                if not math.isfinite(alpha_val) or alpha_val < 0:
                    raise ValueError("alpha must be finite and non-negative.")
                self.alpha_scalar = alpha_val
            elif isinstance(alpha, Sequence) and not isinstance(alpha, (str, bytes)):
                if len(alpha) != 3:
                    raise ValueError("alpha sequence must contain exactly 3 values.")
                parsed_alpha = [float(value) for value in alpha]
                if any(not math.isfinite(value) or value < 0 for value in parsed_alpha):
                    raise ValueError("alpha values must be finite and non-negative.")
                alpha_tensor = torch.tensor(parsed_alpha, dtype=torch.float32)
            else:
                raise TypeError("alpha must be None, a float, or a 3-element sequence.")
        self.register_buffer("alpha_weights", alpha_tensor)
        if class_weights is None:
            parsed_class_weights = [1.0, 1.0, 1.0]
        else:
            if isinstance(class_weights, np.ndarray):
                if class_weights.ndim != 1 or class_weights.shape[0] != 3:
                    raise ValueError("class_weights must be a 1D array of length 3.")
                parsed_class_weights = [float(value) for value in class_weights.tolist()]
            elif isinstance(class_weights, Sequence) and not isinstance(
                class_weights, (str, bytes)
            ):
                if len(class_weights) != 3:
                    raise ValueError("class_weights sequence must contain exactly 3 values.")
                parsed_class_weights = [float(value) for value in class_weights]
            else:
                raise TypeError("class_weights must be None, a 3-element sequence, or ndarray.")
            if any(not math.isfinite(value) or value < 0 for value in parsed_class_weights):
                raise ValueError("class_weights values must be finite and non-negative.")
        self.register_buffer(
            "class_weights",
            torch.tensor(parsed_class_weights, dtype=torch.float32),
        )
        self.register_buffer(
            "border_layer_weights",
            torch.tensor(parsed_weights, dtype=torch.float32),
        )
        self.last_components: dict[str, float] = {}
        self.epoch_components: dict[str, float] = {}

    def _unpack_targets(
        self, labels: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if labels.ndim == 4 and labels.shape[1] == 2:
            semantic = labels[:, 0].to(device=device, dtype=torch.int64)
            layer_map = labels[:, 1].to(device=device, dtype=torch.int64)
            if torch.any((semantic < -1) | (semantic > BORDER_CLASS)):
                raise ValueError("Semantic targets must contain values in {-1, 0, 1, 2}.")
            if torch.any((layer_map < -1) | (layer_map > self.border_thickness)):
                raise ValueError(
                    f"Border layer targets must contain values in {{-1..{self.border_thickness}}}."
                )
            return semantic, layer_map
        semantic, layer_map = build_unet_v2_targets(
            labels, border_thickness=self.border_thickness
        )
        assert isinstance(semantic, torch.Tensor) and isinstance(layer_map, torch.Tensor)
        return (
            semantic.to(device=device, dtype=torch.int64),
            layer_map.to(device=device, dtype=torch.int64),
        )

    def forward(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute spatially weighted multiclass focal + class 1/2 soft Dice loss."""
        if logits.ndim != 4 or logits.shape[1] != 3:
            raise ValueError("Logits must have shape (B, 3, H, W).")

        semantic, layer_map = self._unpack_targets(labels, logits.device)
        if semantic.shape != (logits.shape[0], logits.shape[2], logits.shape[3]):
            raise ValueError(
                "Logits and labels must have matching batch and spatial dimensions."
            )

        valid = semantic >= 0
        if not torch.any(valid):
            zero = logits.sum() * 0.0
            self.last_components = {
                "focal_loss": 0.0,
                "dice_loss": 0.0,
                "loss": 0.0,
            }
            return zero

        layer_weights = self.border_layer_weights.to(
            device=logits.device, dtype=torch.float32
        )
        spatial_weights = torch.ones_like(semantic, dtype=torch.float32)
        is_border = semantic == BORDER_CLASS
        for layer_idx in range(1, self.border_thickness + 1):
            spatial_weights[is_border & (layer_map == layer_idx)] = layer_weights[
                layer_idx - 1
            ]

        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits_fp32 = logits.float()
            log_probs = F.log_softmax(logits_fp32, dim=1)
            probs = log_probs.exp()
            safe_targets = semantic.clamp(0, BORDER_CLASS)
            log_p_t = log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
            p_t = probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
            focal_per_pixel = -((1.0 - p_t).clamp_min(0.0) ** self.gamma) * log_p_t
            if self.alpha_weights is not None:
                alpha_map = self.alpha_weights.to(
                    device=logits.device, dtype=torch.float32
                )[safe_targets]
                focal_per_pixel = focal_per_pixel * alpha_map
            elif self.alpha_scalar is not None:
                focal_per_pixel = focal_per_pixel * self.alpha_scalar
            class_weight_map = self.class_weights.to(
                device=logits.device, dtype=torch.float32
            )[safe_targets]
            focal_per_pixel = focal_per_pixel * class_weight_map

            valid_float = valid.to(dtype=torch.float32)
            valid_count = valid_float.sum().clamp_min(1.0)
            focal_loss = (
                focal_per_pixel * spatial_weights * valid_float
            ).sum() / valid_count

            p_interior = probs[:, INTERIOR_CLASS]
            t_interior = (semantic == INTERIOR_CLASS).to(dtype=torch.float32)
            num_interior = 2.0 * (p_interior * t_interior * valid_float).sum()
            den_interior = ((p_interior + t_interior) * valid_float).sum()
            dice_loss_interior = 1.0 - (num_interior + self.epsilon) / (
                den_interior + self.epsilon
            )

            p_border = probs[:, BORDER_CLASS]
            t_border = (semantic == BORDER_CLASS).to(dtype=torch.float32)
            weighted_valid = spatial_weights * valid_float
            num_border = 2.0 * (weighted_valid * p_border * t_border).sum()
            den_border = (weighted_valid * (p_border + t_border)).sum()
            dice_loss_border = 1.0 - (num_border + self.epsilon) / (
                den_border + self.epsilon
            )

            w_interior = float(self.class_weights[INTERIOR_CLASS].item())
            w_border = float(self.class_weights[BORDER_CLASS].item())
            dice_weight_sum = w_interior + w_border
            if dice_weight_sum > 0:
                dice_loss = (
                    w_interior * dice_loss_interior + w_border * dice_loss_border
                ) / dice_weight_sum
            else:
                dice_loss = 0.5 * (dice_loss_interior + dice_loss_border)
            total = self.focal_weight * focal_loss + self.dice_weight * dice_loss

        self.last_components = {
            "focal_loss": float(focal_loss.detach()),
            "dice_loss": float(dice_loss.detach()),
            "loss": float(total.detach()),
        }
        return total


def eval_unet_v2_epoch(
    model: UNetV2,
    device: torch.device,
    eval_loader: Any,
    loss_fn: UNetV2Loss,
    *,
    amp: bool = False,
    progress_description: str = "Validation",
) -> dict[str, float]:
    """Evaluate losses and per-class (1 & 2) precision, recall, F1, accuracy, IoU."""
    model.eval()
    losses: list[float] = []
    focal_losses: list[float] = []
    dice_losses: list[float] = []

    class_tp = np.zeros(2, dtype=np.int64)
    class_fp = np.zeros(2, dtype=np.int64)
    class_fn = np.zeros(2, dtype=np.int64)
    class_tn = np.zeros(2, dtype=np.int64)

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
            if "focal_loss" in components:
                focal_losses.append(float(components["focal_loss"]))
            if "dice_loss" in components:
                dice_losses.append(float(components["dice_loss"]))

            if labels.ndim == 4 and labels.shape[1] == 2:
                semantic_targets = labels[:, 0].to(dtype=torch.int64)
            else:
                semantic_targets, _ = build_unet_v2_targets(labels)
                assert isinstance(semantic_targets, torch.Tensor)
                semantic_targets = semantic_targets.to(
                    device=labels.device, dtype=torch.int64
                )

            predicted_classes = F.softmax(logits.float(), dim=1).argmax(dim=1)
            valid = semantic_targets >= 0

            for idx, cls_id in enumerate((INTERIOR_CLASS, BORDER_CLASS)):
                pred_cls = (predicted_classes == cls_id) & valid
                gt_cls = (semantic_targets == cls_id) & valid
                class_tp[idx] += int((pred_cls & gt_cls).sum())
                class_fp[idx] += int((pred_cls & ~gt_cls).sum())
                class_fn[idx] += int((~pred_cls & gt_cls).sum())
                class_tn[idx] += int((~pred_cls & ~gt_cls & valid).sum())

    epsilon = 1e-8
    result: dict[str, float] = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "focal_loss": float(np.mean(focal_losses)) if focal_losses else 0.0,
        "dice_loss": float(np.mean(dice_losses)) if dice_losses else 0.0,
    }

    for idx, cls_id in enumerate((INTERIOR_CLASS, BORDER_CLASS)):
        tp = int(class_tp[idx])
        fp = int(class_fp[idx])
        fn = int(class_fn[idx])
        tn = int(class_tn[idx])
        total_pixels = tp + fp + fn + tn
        precision = tp / (tp + fp + epsilon) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn + epsilon) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn + epsilon) if (2 * tp + fp + fn) > 0 else 0.0
        accuracy = (tp + tn) / max(1, total_pixels)
        iou = tp / (tp + fp + fn + epsilon) if (tp + fp + fn) > 0 else 0.0
        prefix = f"class_{cls_id}"
        result[f"{prefix}_precision"] = precision
        result[f"{prefix}_recall"] = recall
        result[f"{prefix}_f1"] = f1
        result[f"{prefix}_accuracy"] = accuracy
        result[f"{prefix}_iou"] = iou

    return result


def render_unet_v2_grid(
    image: np.ndarray,
    gt_semantic: np.ndarray,
    pred_semantic: np.ndarray,
) -> Image.Image:
    """Render a 1x3 grid: input image (left), GT labels (middle), model output (right)."""
    orig_rgb = _image_to_rgb(image)
    gt_rgb = SEMANTIC_PALETTE[np.clip(gt_semantic, 0, 2)]
    pred_rgb = SEMANTIC_PALETTE[np.clip(pred_semantic, 0, 2)]
    height, width = orig_rgb.shape[:2]
    header_height = 24
    gap = 4
    panels = [
        ("Input Image", orig_rgb),
        ("GT Labels (0=bg, 1=int, 2=border)", gt_rgb),
        ("Model Output (0=bg, 1=int, 2=border)", pred_rgb),
    ]
    canvas = Image.new(
        "RGB", (len(panels) * width + (len(panels) - 1) * gap, height + header_height), (20, 20, 20)
    )
    draw = ImageDraw.Draw(canvas)
    for idx, (title, panel_rgb) in enumerate(panels):
        x_offset = idx * (width + gap)
        draw.text((x_offset + 4, 4), title, fill=(240, 240, 240))
        canvas.paste(Image.fromarray(panel_rgb), (x_offset, header_height))
    return canvas


def save_unet_v2_visualizations(
    model: UNetV2,
    device: torch.device,
    data_loader: Any,
    output_dir: str | Path,
    *,
    max_samples: int = 4,
    image_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Save 1x3 input/GT/prediction visualization PNGs and metadata for a split."""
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
            images_dev = images.to(device)
            pred_classes = model.predict_classes(images_dev).cpu().numpy()
            if labels.ndim == 4 and labels.shape[1] == 2:
                gt_sem_batch = labels[:, 0].cpu().numpy()
            else:
                gt_sem_tensor, _ = build_unet_v2_targets(labels)
                assert isinstance(gt_sem_tensor, torch.Tensor)
                gt_sem_batch = gt_sem_tensor.cpu().numpy()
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
                panel = render_unet_v2_grid(
                    images_np[b], gt_sem_batch[b], pred_classes[b]
                )
                file_path = out_path / f"{sample_index:04d}_{stem}.png"
                panel.save(file_path)
                saved_records.append(
                    {
                        "index": sample_index,
                        "image_id": name,
                        "path": str(file_path),
                    }
                )
                sample_index += 1
            if sample_index >= max_samples:
                break

    (out_path / "metadata.json").write_text(
        json.dumps(saved_records, indent=2), encoding="utf-8"
    )
    return saved_records
