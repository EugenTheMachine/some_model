"""Binary semantic segmentation and contrastive pixel embeddings with a U-Net."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from .semantic import SemanticSegmentationUNet


class UNetV3Output(NamedTuple):
    """Network outputs: one binary logit map and a dense embedding map."""

    semantic_logits: torch.Tensor
    embeddings: torch.Tensor


class UNetV3(SemanticSegmentationUNet):
    """U-Net with a binary foreground head and per-pixel embedding head."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128, 256, 512),
        embedding_dim: int = 16,
    ) -> None:
        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer.")
        super().__init__(in_channels=in_channels, channels=channels)
        del self.output
        self.semantic_head = nn.Conv2d(channels[0], 1, kernel_size=1)
        self.embedding_head = nn.Conv2d(
            channels[0], embedding_dim, kernel_size=1
        )
        self.embedding_dim = embedding_dim

    def forward(self, inputs: torch.Tensor) -> UNetV3Output:
        """Return binary logits (B, 1, H, W) and embeddings (B, D, H, W)."""
        if inputs.ndim == 3:
            if self.input_channels != 1:
                raise ValueError(
                    f"3D (B, H, W) input requires in_channels=1, "
                    f"got {self.input_channels}."
                )
            inputs = inputs.unsqueeze(1)
        elif inputs.ndim != 4:
            raise ValueError(
                "UNetV3 input must have shape (B, H, W) or (B, C, H, W)."
            )
        features = self.forward_features(inputs)
        return UNetV3Output(
            self.semantic_head(features),
            self.embedding_head(features),
        )

    @torch.no_grad()
    def predict_probabilities(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return per-pixel foreground probabilities with shape (B, H, W)."""
        return torch.sigmoid(self.forward(inputs).semantic_logits[:, 0])

    @torch.no_grad()
    def predict_classes(
        self, inputs: torch.Tensor, threshold: float = 0.5
    ) -> torch.Tensor:
        """Return the binary foreground map with shape (B, H, W)."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1].")
        return (self.predict_probabilities(inputs) >= threshold).to(torch.int64)

    @torch.no_grad()
    def predict_instances(
        self,
        inputs: torch.Tensor,
        *,
        threshold: float = 0.5,
        cluster_eps: float = 0.5,
    ) -> torch.Tensor:
        """Cluster foreground embeddings and return zero-background instance maps.

        Clustering receives only pixels selected by the binary semantic head.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1].")
        if not math.isfinite(cluster_eps) or cluster_eps <= 0:
            raise ValueError("cluster_eps must be finite and positive.")
        from sklearn.cluster import Birch

        output = self.forward(inputs)
        foreground = torch.sigmoid(output.semantic_logits[:, 0]) >= threshold
        instance_maps = torch.zeros_like(foreground, dtype=torch.int32)
        for batch_index in range(inputs.shape[0]):
            foreground_pixels = foreground[batch_index]
            if not torch.any(foreground_pixels):
                continue
            pixel_embeddings = (
                output.embeddings[batch_index]
                .permute(1, 2, 0)[foreground_pixels]
                .float()
                .cpu()
                .numpy()
            )
            labels = Birch(
                threshold=cluster_eps,
                branching_factor=50,
                n_clusters=None,
            ).fit_predict(pixel_embeddings)
            instance_maps[batch_index][foreground_pixels] = torch.as_tensor(
                labels + 1,
                device=instance_maps.device,
                dtype=instance_maps.dtype,
            )
        return instance_maps


class UNetV3Loss(nn.Module):
    """Binary BCE plus the discriminative instance embedding loss."""

    def __init__(
        self,
        embedding_dim: int = 16,
        semantic_weight: float = 1.0,
        variance_weight: float = 1.0,
        distance_weight: float = 1.0,
        regularization_weight: float = 0.001,
        delta_variance: float = 0.5,
        delta_distance: float = 1.5,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer.")
        for name, value in (
            ("semantic_weight", semantic_weight),
            ("variance_weight", variance_weight),
            ("distance_weight", distance_weight),
            ("regularization_weight", regularization_weight),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        if semantic_weight + variance_weight + distance_weight + regularization_weight <= 0:
            raise ValueError("At least one loss weight must be positive.")
        if not math.isfinite(delta_variance) or delta_variance <= 0:
            raise ValueError("delta_variance must be finite and positive.")
        if not math.isfinite(delta_distance) or delta_distance <= 0:
            raise ValueError("delta_distance must be finite and positive.")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive.")
        self.embedding_dim = int(embedding_dim)
        self.semantic_weight = float(semantic_weight)
        self.variance_weight = float(variance_weight)
        self.distance_weight = float(distance_weight)
        self.regularization_weight = float(regularization_weight)
        self.delta_variance = float(delta_variance)
        self.delta_distance = float(delta_distance)
        self.epsilon = float(epsilon)
        self.last_components: dict[str, float] = {}
        self.epoch_components: dict[str, float] = {}

    def forward(
        self, outputs: UNetV3Output, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute BCE and discriminative losses from instance-ID targets."""
        semantic_logits = outputs.semantic_logits
        embeddings = outputs.embeddings
        if (
            semantic_logits.ndim != 4
            or semantic_logits.shape[1] != 1
            or embeddings.ndim != 4
            or embeddings.shape[1] != self.embedding_dim
            or embeddings.shape[0] != semantic_logits.shape[0]
            or embeddings.shape[2:] != semantic_logits.shape[2:]
        ):
            raise ValueError(
                "Expected semantic logits (B, 1, H, W) and embeddings "
                f"(B, {self.embedding_dim}, H, W)."
            )
        if labels.ndim == 4 and labels.shape[1] == 1:
            labels = labels[:, 0]
        if labels.ndim != 3 or labels.shape != (
            semantic_logits.shape[0],
            semantic_logits.shape[2],
            semantic_logits.shape[3],
        ):
            raise ValueError("Instance labels must have shape (B, H, W).")
        labels = labels.to(device=semantic_logits.device, dtype=torch.int64)
        if torch.any(labels < -1):
            raise ValueError("Instance labels must be -1 (ignore), 0, or positive IDs.")

        valid = labels >= 0
        with torch.autocast(device_type=semantic_logits.device.type, enabled=False):
            logits = semantic_logits[:, 0].float()
            targets = (labels > 0).float()
            valid_float = valid.float()
            if torch.any(valid):
                semantic_loss = (
                    F.binary_cross_entropy_with_logits(
                        logits, targets, reduction="none"
                    )
                    * valid_float
                ).sum() / valid_float.sum().clamp_min(1.0)
            else:
                semantic_loss = logits.sum() * 0.0

            variance_terms: list[torch.Tensor] = []
            means_by_image: list[torch.Tensor] = []
            embeddings_fp32 = embeddings.float()
            for batch_index in range(labels.shape[0]):
                instance_ids = torch.unique(labels[batch_index])
                instance_ids = instance_ids[instance_ids > 0]
                means: list[torch.Tensor] = []
                for instance_id in instance_ids:
                    pixel_embeddings = embeddings_fp32[batch_index][
                        :, labels[batch_index] == instance_id
                    ].transpose(0, 1)
                    mean = pixel_embeddings.mean(dim=0)
                    means.append(mean)
                    distances = torch.sqrt(
                        (pixel_embeddings - mean).square().sum(dim=1)
                        + self.epsilon
                    )
                    variance_terms.append(
                        F.relu(distances - self.delta_variance).square().mean()
                    )
                if means:
                    means_by_image.append(torch.stack(means))

            zero = embeddings_fp32.sum() * 0.0
            variance_loss = (
                torch.stack(variance_terms).mean() if variance_terms else zero
            )
            distance_terms: list[torch.Tensor] = []
            regularization_terms: list[torch.Tensor] = []
            for means in means_by_image:
                regularization_terms.extend(
                    torch.sqrt(means.square().sum(dim=1) + self.epsilon).unbind()
                )
                if means.shape[0] > 1:
                    pair_distances = torch.pdist(means, p=2)
                    distance_terms.append(
                        F.relu(
                            2.0 * self.delta_distance
                            - pair_distances.clamp_min(self.epsilon)
                        )
                        .square()
                        .mean()
                    )
            distance_loss = (
                torch.stack(distance_terms).mean() if distance_terms else zero
            )
            regularization_loss = (
                torch.stack(regularization_terms).mean()
                if regularization_terms
                else zero
            )
            total = (
                self.semantic_weight * semantic_loss
                + self.variance_weight * variance_loss
                + self.distance_weight * distance_loss
                + self.regularization_weight * regularization_loss
            )

        self.last_components = {
            "semantic_loss": float(semantic_loss.detach()),
            "variance_loss": float(variance_loss.detach()),
            "distance_loss": float(distance_loss.detach()),
            "regularization_loss": float(regularization_loss.detach()),
            "loss": float(total.detach()),
        }
        return total


def eval_unet_v3_epoch(
    model: UNetV3,
    device: torch.device,
    eval_loader: Any,
    loss_fn: UNetV3Loss,
    *,
    amp: bool = False,
    progress_description: str = "Validation",
) -> dict[str, float]:
    """Evaluate the total loss and binary semantic segmentation metrics."""
    model.eval()
    losses: list[float] = []
    component_values: dict[str, list[float]] = {}
    true_positive = false_positive = false_negative = true_negative = 0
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
                outputs = model(images)
                loss = loss_fn(outputs, labels)
            losses.append(float(loss.detach()))
            for name, value in loss_fn.last_components.items():
                component_values.setdefault(name, []).append(value)
            targets = labels[:, 0] if labels.ndim == 4 else labels
            valid = targets >= 0
            prediction = outputs.semantic_logits[:, 0] >= 0
            actual = targets > 0
            true_positive += int((prediction & actual & valid).sum())
            false_positive += int((prediction & ~actual & valid).sum())
            false_negative += int((~prediction & actual & valid).sum())
            true_negative += int((~prediction & ~actual & valid).sum())

    epsilon = 1e-8
    result = {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "precision": true_positive / (true_positive + false_positive + epsilon),
        "recall": true_positive / (true_positive + false_negative + epsilon),
        "accuracy": (true_positive + true_negative)
        / max(1, true_positive + false_positive + false_negative + true_negative),
        "iou": true_positive / (true_positive + false_positive + false_negative + epsilon),
    }
    result["f1"] = (
        2.0 * result["precision"] * result["recall"]
        / (result["precision"] + result["recall"] + epsilon)
    )
    for name, values in component_values.items():
        if name != "loss":
            result[name] = float(np.mean(values))
    return result


def save_unet_v3_visualizations(
    model: UNetV3,
    device: torch.device,
    data_loader: Any,
    output_dir: str | Path,
    *,
    max_samples: int = 4,
    image_names: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Save input, GT instances, semantic predictions, and predicted instances."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.eval()
    records: list[dict[str, Any]] = []
    sample_index = 0
    with torch.no_grad():
        for batch in data_loader:
            images, labels = batch[:2]
            image_device = images.to(device)
            semantic = model.predict_classes(image_device).cpu().numpy()
            instances = model.predict_instances(image_device).cpu().numpy()
            label_maps = labels[:, 0].cpu().numpy() if labels.ndim == 4 else labels.numpy()
            for index in range(images.shape[0]):
                if sample_index >= max_samples:
                    break
                image = images[index].cpu().numpy()
                if image.ndim == 3:
                    image = np.moveaxis(image, 0, -1)
                if image.ndim == 2:
                    image = image[..., None]
                if image.shape[-1] == 1:
                    image = np.repeat(image, 3, axis=-1)
                image = np.asarray(image, dtype=np.float32)
                low, high = float(image.min()), float(image.max())
                if high > low:
                    image = (image - low) / (high - low)
                image_rgb = np.clip(image * 255.0, 0, 255).astype(np.uint8)
                gt_map = label_maps[index]
                rng = np.random.default_rng(42)
                gt_colors = np.zeros((*gt_map.shape, 3), dtype=np.uint8)
                pred_colors = np.zeros((*instances[index].shape, 3), dtype=np.uint8)
                for instance_id in np.unique(gt_map):
                    if instance_id > 0:
                        gt_colors[gt_map == instance_id] = rng.integers(
                            64, 256, size=3, dtype=np.uint8
                        )
                for instance_id in np.unique(instances[index]):
                    if instance_id > 0:
                        pred_colors[instances[index] == instance_id] = rng.integers(
                            64, 256, size=3, dtype=np.uint8
                        )
                semantic_rgb = np.repeat(
                    (semantic[index][..., None] * 255).astype(np.uint8), 3, axis=-1
                )
                panels = [
                    ("Image", image_rgb),
                    ("GT instances", gt_colors),
                    ("Predicted foreground", semantic_rgb),
                    ("Predicted instances", pred_colors),
                ]
                height, width = image_rgb.shape[:2]
                header_height = 22
                canvas = Image.new(
                    "RGB", (len(panels) * width, height + header_height), (20, 20, 20)
                )
                draw = ImageDraw.Draw(canvas)
                for panel_index, (title, panel) in enumerate(panels):
                    x = panel_index * width
                    draw.text((x + 4, 4), title, fill=(240, 240, 240))
                    canvas.paste(Image.fromarray(panel), (x, header_height))
                name = (
                    image_names[sample_index]
                    if image_names and sample_index < len(image_names)
                    else f"sample_{sample_index:04d}"
                )
                path = out_path / f"{sample_index:04d}_{Path(name).stem}.png"
                canvas.save(path)
                records.append(
                    {"index": sample_index, "image_id": name, "path": str(path)}
                )
                sample_index += 1
            if sample_index >= max_samples:
                break
    (out_path / "metadata.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    return records
