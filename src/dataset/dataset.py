"""In-memory image/mask dataset and variable-channel batch collation."""

# pylint: disable=invalid-name

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentations import Augmentations
from .utils import (
    build_unet_v2_targets,
    preprocess_unet_v2_image,
    resize_mask_nearest,
)


class Segmentation_Dataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Keep source arrays in CPU memory and augment on access."""

    def __init__(
        self,
        img: Sequence[np.ndarray | torch.Tensor],
        label: Sequence[np.ndarray | torch.Tensor],
        common_transforms: bool = True,
        metadata: Sequence[dict[str, Any] | None] | None = None,
        size: tuple[int, int] = (256, 256),
        augmentation_dict: dict[str, Any] | None = None,
        dim_in: int = 3,
        *,
        debug: bool = False,
        channel_invariant: bool = False,
        random_seed: int | None = None,
        mode: str = "train",
        augmentation_type: str = "minimal",
        binarize_masks: bool = False,
        target_mode: str = "instance",
        squeeze_image_channel: bool | None = None,
        border_thickness: int = 2,
    ) -> None:
        self.X = list(img)
        self.Y = list(label)
        self.common_transforms = common_transforms
        if target_mode not in {"instance", "binary", "unet_v2"}:
            raise ValueError("target_mode must be 'instance', 'binary', or 'unet_v2'.")
        if binarize_masks and target_mode == "instance":
            target_mode = "binary"
        self.target_mode = target_mode
        self.binarize_masks = target_mode == "binary"
        if len(self.X) != len(self.Y):
            raise ValueError("The number of images and labels must be the same.")
        self.metadata = (
            list(metadata)
            if metadata
            else [None] * len(self.X)
        )
        if len(self.X) != len(self.metadata):
            raise ValueError("The number of images and metadata must be the same.")
        if len(size) != 2 or any(dimension <= 0 for dimension in size):
            raise ValueError("size must contain two positive dimensions.")
        if mode not in {"train", "test"}:
            raise ValueError("mode must be either 'train' or 'test'.")
        self.size = tuple(int(dimension) for dimension in size)
        if squeeze_image_channel is None:
            self.squeeze_image_channel = target_mode == "unet_v2" and dim_in == 1
        else:
            self.squeeze_image_channel = bool(squeeze_image_channel)
        if self.target_mode == "unet_v2":
            if dim_in != 1:
                raise ValueError("unet_v2 requires grayscale inputs with dim_in=1.")
            self.X = [preprocess_unet_v2_image(image, self.size) for image in self.X]
            processed_labels: list[np.ndarray] = []
            for mask in self.Y:
                resized_mask = resize_mask_nearest(mask, self.size)
                semantic, layer_map = build_unet_v2_targets(
                    resized_mask, border_thickness=border_thickness
                )
                processed_labels.append(
                    np.stack([semantic, layer_map], axis=0).astype(
                        np.int32, copy=False
                    )
                )
            self.Y = processed_labels
        self.Augmenter = Augmentations(
            augmentation_dict=augmentation_dict,
            debug=debug,
            shape=self.size,
            dim_in=dim_in,
            channel_invariant=channel_invariant,
            random_seed=random_seed,
            mode=mode,
            augmentation_type=augmentation_type,
            skip_normalization=self.target_mode == "unet_v2",
            preserve_label_values=self.target_mode == "unet_v2",
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.X[index]
        label = self.Y[index]
        metadata = self.metadata[index]
        apply_augmentations = self.common_transforms and (
            self.target_mode != "unet_v2" or self.Augmenter.mode == "train"
        )
        if apply_augmentations:
            data, label = self.Augmenter(data, label, metadata)
        else:
            data, label = self.Augmenter.to_tensor(data, label)

        if label.ndim == 2:
            label = label.unsqueeze(0)
        if data.ndim == 2:
            data = data.unsqueeze(0)
        if data.ndim != 3 or label.ndim != 3:
            raise ValueError("Transformed image and label must be CHW tensors.")
        if self.binarize_masks:
            label = (label != 0).to(dtype=torch.int32)
        if data.shape[-2:] != label.shape[-2:]:
            raise ValueError("Transformed image and label dimensions differ.")
        if not torch.isfinite(data).all():
            raise ValueError("Transformed image contains NaN or infinity.")
        if torch.is_floating_point(label) and not torch.isfinite(label).all():
            raise ValueError("Transformed label contains NaN or infinity.")
        if self.squeeze_image_channel and data.shape[0] == 1:
            data = data.squeeze(0)
        return data.to(dtype=torch.float32), label.to(dtype=torch.int32)


def collate_fn(
    data: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack a batch, supporting (H, W) grayscale or padded (C, H, W) images."""
    if not data:
        raise ValueError("Cannot collate an empty batch.")
    images, labels = zip(*data)
    all_2d = all(image.ndim == 2 for image in images)
    all_3d = all(image.ndim == 3 for image in images)
    if not (all_2d or all_3d):
        raise ValueError("Each image must have shape (H, W) or (C, H, W).")
    if any(label.ndim == 2 for label in labels):
        labels = tuple(
            label.unsqueeze(0) if label.ndim == 2 else label for label in labels
        )
    if any(label.ndim != 3 or label.shape[0] not in {1, 2} for label in labels):
        raise ValueError("Each label must have shape (1, H, W) or (2, H, W).")
    label_channels = labels[0].shape[0]
    if any(label.shape[0] != label_channels for label in labels):
        raise ValueError("Labels in a batch must have the same channel count.")
    height, width = images[0].shape[-2:]
    if any(image.shape[-2:] != (height, width) for image in images):
        raise ValueError("Images in a batch must have equal spatial dimensions.")
    if any(label.shape[-2:] != (height, width) for label in labels):
        raise ValueError("Labels and images in a batch must have equal dimensions.")
    if all_2d:
        lengths = torch.ones(len(images), dtype=torch.int32)
        batch_images = torch.stack(
            [image.to(dtype=torch.float32) for image in images]
        )
    else:
        lengths = torch.tensor([image.shape[0] for image in images], dtype=torch.int32)
        max_channels = int(lengths.max())
        batch_images = torch.zeros(
            (len(images), max_channels, height, width), dtype=torch.float32
        )
        for index, image in enumerate(images):
            batch_images[index, : image.shape[0]] = image.to(dtype=torch.float32)
    batch_labels = torch.stack(
        [label.to(dtype=torch.int32) for label in labels]
    )
    return batch_images, batch_labels, lengths
