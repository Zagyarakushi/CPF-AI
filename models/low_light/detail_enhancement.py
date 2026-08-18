from torch import nn


class DetailEnhancement(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.input_proj = nn.Conv2d(
            dim * 3,
            dim,
            kernel_size=1,
        )

        self.block = nn.Sequential(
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

        self.output_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
        )

    def forward(self, hf):

        x = self.input_proj(hf)

        residual = x

        x = self.block(x)

        x = x + residual

        x = self.output_proj(x)

        return x
