import math

import torch
from torch import nn


# ==========================================================
# Timestep embedding
# ==========================================================


class TimestepEmbedding(nn.Module):
    """
    Sinusoidal timestep embedding followed by
    a small MLP.

    Input:
        [B]

    Output:
        [B, dimension]
    """

    def __init__(
        self,
        dimension,
    ):

        super().__init__()

        self.dimension = dimension

        self.mlp = nn.Sequential(
            nn.Linear(
                dimension,
                dimension * 4,
            ),
            nn.GELU(),
            nn.Linear(
                dimension * 4,
                dimension,
            ),
        )

    def forward(
        self,
        timestep,
    ):

        half_dimension = (
            self.dimension // 2
        )

        frequency = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half_dimension,
                device=timestep.device,
                dtype=timestep.dtype,
            )
            / half_dimension
        )

        embedding = (
            timestep[:, None]
            * frequency[None, :]
        )

        embedding = torch.cat(
            [
                torch.sin(embedding),
                torch.cos(embedding),
            ],
            dim=1,
        )

        # Handle odd dimensions.
        if embedding.shape[1] < self.dimension:

            embedding = torch.nn.functional.pad(
                embedding,
                (
                    0,
                    self.dimension
                    - embedding.shape[1],
                ),
            )

        return self.mlp(
            embedding
        )


# ==========================================================
# Convolutional feature block
# ==========================================================


class ConvFeatureBlock(nn.Module):
    """
    Small residual convolutional block.
    """

    def __init__(
        self,
        dim,
    ):

        super().__init__()

        self.conv1 = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=1,
        )

        self.activation = nn.GELU()

        self.conv2 = nn.Conv2d(
            dim,
            dim,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        x,
    ):

        residual = x

        x = self.conv1(
            x
        )

        x = self.activation(
            x
        )

        x = self.conv2(
            x
        )

        return x + residual


# ==========================================================
# Multi-head attention
# ==========================================================


class MultiHeadAttention(nn.Module):
    """
    Standard multi-head self-attention.

    Input:
        [B, tokens, dim]

    Output:
        [B, tokens, dim]
    """

    def __init__(
        self,
        dim,
        heads,
    ):

        super().__init__()

        if dim % heads != 0:

            raise ValueError(
                "dim must be divisible by heads."
            )

        self.dim = dim

        self.heads = heads

        self.head_dim = (
            dim // heads
        )

        self.scale = (
            self.head_dim ** -0.5
        )

        self.qkv = nn.Linear(
            dim,
            dim * 3,
        )

        self.output = nn.Linear(
            dim,
            dim,
        )

    def forward(
        self,
        x,
    ):

        batch, tokens, dim = (
            x.shape
        )

        qkv = self.qkv(
            x
        )

        qkv = qkv.reshape(
            batch,
            tokens,
            3,
            self.heads,
            self.head_dim,
        )

        qkv = qkv.permute(
            2,
            0,
            3,
            1,
            4,
        )

        query = qkv[0]

        key = qkv[1]

        value = qkv[2]

        attention = (
            query @ key.transpose(
                -2,
                -1,
            )
        )

        attention = (
            attention
            * self.scale
        )

        attention = torch.softmax(
            attention,
            dim=-1,
        )

        output = (
            attention @ value
        )

        output = output.transpose(
            1,
            2,
        )

        output = output.reshape(
            batch,
            tokens,
            dim,
        )

        return self.output(
            output
        )


# ==========================================================
# Transformer block
# ==========================================================


class TransformerBlock(nn.Module):
    """
    Pre-normalised Transformer block.

    Input:
        [B, tokens, dim]

    Output:
        [B, tokens, dim]
    """

    def __init__(
        self,
        dim,
        heads,
        mlp_ratio=4,
    ):

        super().__init__()

        self.norm1 = nn.LayerNorm(
            dim
        )

        self.attention = (
            MultiHeadAttention(
                dim,
                heads,
            )
        )

        self.norm2 = nn.LayerNorm(
            dim
        )

        hidden_dim = (
            dim * mlp_ratio
        )

        self.mlp = nn.Sequential(
            nn.Linear(
                dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                hidden_dim,
                dim,
            ),
        )

    def forward(
        self,
        x,
    ):

        x = (
            x
            + self.attention(
                self.norm1(x)
            )
        )

        x = (
            x
            + self.mlp(
                self.norm2(x)
            )
        )

        return x