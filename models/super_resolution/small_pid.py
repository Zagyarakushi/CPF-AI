
import torch
from torch import nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Reweight feature channels according to their global importance."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()

        hidden = max(channels // reduction, 4)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(self.pool(x))


class PiDStyleBlock(nn.Module):
    """Lightweight local processing with channel attention and a skip connection."""

    def __init__(self, channels: int):
        super().__init__()

        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            ChannelAttention(channels),
        )

        self.res_scale = 0.2

    def forward(self, x):
        return x + self.res_scale * self.body(x)


class SmallPiDSuperResolution(nn.Module):
    """
    Compact, deterministic, PiD-inspired super-resolution model.

    Input:
        [B, 3, H, W], RGB values in [0, 1]

    Output:
        [B, 3, H*scale, W*scale], RGB values in [0, 1]
    """

    def __init__(
        self,
        scale: int = 2,
        channels: int = 24,
        num_blocks: int = 3,
    ):
        super().__init__()

        if scale not in (2, 3, 4):
            raise ValueError("scale must be 2, 3, or 4")

        if channels < 4:
            raise ValueError("channels must be at least 4")

        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")

        self.scale = scale

        self.head = nn.Conv2d(
            3, channels, kernel_size=3, padding=1
        )

        self.blocks = nn.Sequential(
            *[
                PiDStyleBlock(channels)
                for _ in range(num_blocks)
            ]
        )

        self.body_tail = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1
        )

        self.upsample = nn.Sequential(
            nn.Conv2d(
                channels,
                channels * (scale ** 2),
                kernel_size=3,
                padding=1,
            ),
            nn.PixelShuffle(scale),
            nn.GELU(),
            nn.Conv2d(
                channels, 3, kernel_size=3, padding=1
            ),
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                "Expected input shaped [B, 3, H, W]"
            )

        # Simple baseline preserves the original image structure.
        baseline = F.interpolate(
            x,
            scale_factor=self.scale,
            mode="bicubic",
            align_corners=False,
        )

        # Extract low-resolution features.
        features = self.head(x)

        # Learn local features and channel relationships.
        processed = self.blocks(features)

        # Global feature skip connection.
        features = features + self.body_tail(processed)

        # Predict the high-resolution residual.
        residual = self.upsample(features)

        # Add predicted detail to bicubic interpolation.
        output = baseline + residual

        return output.clamp(0.0, 1.0)
