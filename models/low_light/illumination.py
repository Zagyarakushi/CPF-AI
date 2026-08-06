import torch
from torch import nn


class IlluminationEstimator(nn.Module):

    def __init__(self, c):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, 3, 1, 1), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1), nn.GELU()
        )

        self.map = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1), nn.GELU(), nn.Conv2d(c, 1, 3, 1, 1)
        )

    def forward(self, x):

        feat = self.encoder(x)

        illum = torch.sigmoid(self.map(feat))

        return feat, illum
