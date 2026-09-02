import torch
from torch import nn


class FrequencyFusion(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.projection = nn.Conv2d(
            dim * 2,
            dim,
            kernel_size=1,
        )

        self.block = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=1,
            ),
        )

    def forward(
        self,
        ll,
        hf,
    ):

        x = torch.cat(
            [
                ll,
                hf,
            ],
            dim=1,
        )

        x = self.projection(x)

        residual = x

        x = self.block(x)

        return x + residual
