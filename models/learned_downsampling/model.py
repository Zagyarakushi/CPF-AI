
import torch
from torch import nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 4)

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            ChannelAttention(channels),
        )

    def forward(self, x):
        return x + 0.2 * self.body(x)


class LearnedDownsampler(nn.Module):
    """
    Learned RGB downsampler for 2x reduction.

    Input:  [B, 3, H, W], values in [0, 1]
    Output: [B, 3, H/2, W/2]

    The output is bicubic downsampling plus a learned,
    bounded correction.
    """

    def __init__(self, channels=16, num_blocks=2, residual_limit=0.1):
        super().__init__()

        self.residual_limit = residual_limit

        self.head = nn.Conv2d(3, channels, 3, padding=1)

        self.blocks = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(num_blocks)]
        )

        self.tail = nn.Conv2d(
            channels, channels, 3, padding=1
        )

        # Stride 2 performs spatial reduction.
        self.reduce = nn.Conv2d(
            channels, 3, kernel_size=4, stride=2, padding=1
        )

        # Start close to bicubic by initially predicting no residual.
        nn.init.zeros_(self.reduce.weight)
        nn.init.zeros_(self.reduce.bias)

    def forward(self, high):
        if high.ndim != 4 or high.shape[1] != 3:
            raise ValueError("Expected [B, 3, H, W] RGB input")

        if high.shape[-2] % 2 or high.shape[-1] % 2:
            raise ValueError("Input height and width must be even")

        baseline = F.interpolate(
            high,
            scale_factor=0.5,
            mode="bicubic",
            align_corners=False,
        ).clamp(0.0, 1.0)

        features = self.head(high)
        features = features + self.tail(self.blocks(features))

        correction = self.residual_limit * torch.tanh(
            self.reduce(features)
        )

        return (baseline + correction).clamp(0.0, 1.0)


class SuperResolutionNet(nn.Module):
    """
    Lightweight 2x super-resolution network.

    Input:  [B, 3, H, W]
    Output: [B, 3, 2H, 2W]
    """

    def __init__(self, channels=24, num_blocks=3):
        super().__init__()

        self.head = nn.Conv2d(3, channels, 3, padding=1)

        self.blocks = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(num_blocks)]
        )

        self.tail = nn.Conv2d(
            channels, channels, 3, padding=1
        )

        self.upsample = nn.Sequential(
            nn.Conv2d(
                channels, channels * 4, 3, padding=1
            ),
            nn.PixelShuffle(2),
            nn.GELU(),
            nn.Conv2d(channels, 3, 3, padding=1),
        )

    def forward(self, low):
        baseline = F.interpolate(
            low,
            scale_factor=2,
            mode="bicubic",
            align_corners=False,
        )

        features = self.head(low)
        features = features + self.tail(self.blocks(features))

        residual = self.upsample(features)

        return (baseline + residual).clamp(0.0, 1.0)


class JointDownsamplingSR(nn.Module):
    """End-to-end downsampling and super-resolution pipeline."""

    def __init__(
        self,
        down_channels=16,
        down_blocks=2,
        sr_channels=24,
        sr_blocks=3,
        residual_limit=0.1,
    ):
        super().__init__()

        self.downsampler = LearnedDownsampler(
            channels=down_channels,
            num_blocks=down_blocks,
            residual_limit=residual_limit,
        )

        self.super_resolver = SuperResolutionNet(
            channels=sr_channels,
            num_blocks=sr_blocks,
        )

    def forward(self, high):
        low = self.downsampler(high)
        reconstructed = self.super_resolver(low)

        return low, reconstructed
