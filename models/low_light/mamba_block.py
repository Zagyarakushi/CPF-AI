from torch import nn

# ==========================================================
# Mamba3 import with CPU fallback
# ==========================================================

try:
    from mamba_ssm import Mamba3

    print("Using real Mamba3 backend.")


except ImportError:

    print("mamba_ssm not found. Using CPU fallback.")

    class Mamba3(nn.Module):
        """
        CPU fallback implementation.

        This is NOT the real Mamba3.
        It only provides the same interface so the
        architecture can be developed and tested.
        """

        def __init__(self, d_model, **kwargs):
            super().__init__()

            self.net = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Linear(d_model * 4, d_model),
            )

        def forward(self, x):

            return self.net(x)


# ==========================================================
# Mamba3 Block
# ==========================================================


class Mamba3Block(nn.Module):
    """
    BCHW -> (B, HW, C) -> Mamba3 -> BCHW
    """

    def __init__(
        self,
        dim,
        d_state=128,
        headdim=64,
        mimo_rank=4,
        chunk_size=16,
        is_mimo=True,
        outproj_norm=False,
    ):

        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.mamba = Mamba3(
            d_model=dim,
            d_state=d_state,
            headdim=headdim,
            is_mimo=is_mimo,
            mimo_rank=mimo_rank,
            chunk_size=chunk_size,
            is_outproj_norm=outproj_norm,
        )

    def forward(self, x):

        # x = B,C,H,W

        B, C, H, W = x.shape

        residual = x

        # BCHW -> B,HW,C

        x = x.flatten(2).transpose(1, 2)

        x = self.norm(x)

        x = self.mamba(x)

        # B,HW,C -> BCHW

        x = x.transpose(1, 2).reshape(B, C, H, W)

        return x + residual
