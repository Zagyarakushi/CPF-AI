from torch import nn


class DetailEnhancement(nn.Module):
    """
    High-frequency detail enhancement module.

    Input:
        HF wavelet features:
        B x (3*C) x H x W

        where:
        HL + LH + HH are concatenated

    Output:
        Enhanced high-frequency features:
        B x C x H x W
    """

    def __init__(self, dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, hf):
        """
        hf:
            Concatenated wavelet high-frequency bands

            [HL, LH, HH]

            Shape:
            B x 3C x H x W
        """

        return self.net(hf)
