import torch
from torch import nn


class IlluminationEstimator(nn.Module):

    def __init__(self, c):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(
                3,
                c,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                c,
                c,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GELU(),
        )

        self.map = nn.Sequential(
            nn.Conv2d(
                c,
                c,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                c,
                1,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
        )

    def forward(self, x):

        feat = self.encoder(x)

        illum = torch.sigmoid(self.map(feat))

        return feat, illum
