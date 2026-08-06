import torch
from torch import nn


class FrequencyFusion(nn.Module):

    def __init__(self, c):

        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(c * 2, c, 1), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1)
        )

    def forward(self, ll, hf):

        return self.net(torch.cat([ll, hf], dim=1))
