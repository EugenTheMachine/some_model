"""Classical U-Net building blocks for UNetV2."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    """Two padded 3x3 convolutions with batch normalization and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply two 3x3 convolution-norm-ReLU blocks."""
        return self.layers(inputs)


class SemanticSegmentationUNet(nn.Module):
    """Encoder-decoder U-Net with skip concatenations and foreground logits."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (32, 64, 128, 256, 512),
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive.")
        if len(channels) < 2 or any(channel <= 0 for channel in channels):
            raise ValueError("channels must contain at least two positive widths.")

        self.encoders = nn.ModuleList()
        current_channels = in_channels
        for width in channels:
            self.encoders.append(DoubleConv(current_channels, width))
            current_channels = width
        self.pools = nn.ModuleList(
            nn.MaxPool2d(kernel_size=2, stride=2)
            for _ in channels[:-1]
        )
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for width in reversed(channels[:-1]):
            self.upconvs.append(
                nn.ConvTranspose2d(current_channels, width, kernel_size=2, stride=2)
            )
            self.decoders.append(DoubleConv(width * 2, width))
            current_channels = width
        self.output = nn.Conv2d(channels[0], 1, kernel_size=1)
        self.input_channels = in_channels
        self.downsampling_factor = 2 ** (len(channels) - 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return one foreground logit per input pixel."""
        return self.output(self.forward_features(inputs))

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the final decoder feature map before the output projection."""
        if inputs.ndim != 4 or inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"Input must have shape (N, {self.input_channels}, H, W)."
            )
        if not inputs.is_floating_point():
            raise TypeError("Model input must be a floating-point tensor.")
        original_height, original_width = inputs.shape[-2:]
        pad_height = (-original_height) % self.downsampling_factor
        pad_width = (-original_width) % self.downsampling_factor
        if pad_height or pad_width:
            inputs = F.pad(inputs, (0, pad_width, 0, pad_height))

        skips: list[torch.Tensor] = []
        features = inputs
        for index, encoder in enumerate(self.encoders):
            features = encoder(features)
            if index < len(self.pools):
                skips.append(features)
                features = self.pools[index](features)

        for upconv, decoder, skip in zip(
            self.upconvs, self.decoders, reversed(skips)
        ):
            features = upconv(features)
            features = decoder(torch.cat((skip, features), dim=1))
        return features[..., :original_height, :original_width]
