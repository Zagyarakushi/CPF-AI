import torch
import torch.nn.functional as F
from torch import nn

from models.super_resolution.blocks import (
    ConvFeatureBlock,
    TimestepEmbedding,
    TransformerBlock,
)

from models.super_resolution.diffusion import (
    FlowMatching,
)


class PiDSuperResolution(nn.Module):
    """
    Small PiD-style super-resolution model.

    Public interface:

        output = model(input_image)

    Input:

        [B, 3, H, W]

    Output:

        [B, 3, scale*H, scale*W]

    The model uses flow matching during training
    and iterative flow sampling during inference.
    """

    def __init__(
        self,
        dim=64,
        num_transformer_blocks=4,
        num_local_blocks=2,
        heads=4,
        scale=2,
        patch_size=4,
        sampling_steps=20,
    ):

        super().__init__()

        # --------------------------------------------------
        # Validate configuration
        # --------------------------------------------------

        if scale not in (
            2,
            4,
            8,
        ):

            raise ValueError(
                "scale must be 2, 4 or 8."
            )

        if dim % heads != 0:

            raise ValueError(
                "dim must be divisible by heads."
            )

        if patch_size <= 0:

            raise ValueError(
                "patch_size must be greater than zero."
            )

        if sampling_steps <= 0:

            raise ValueError(
                "sampling_steps must be greater than zero."
            )

        self.dim = dim

        self.scale = scale

        self.patch_size = (
            patch_size
        )

        self.sampling_steps = (
            sampling_steps
        )

        # --------------------------------------------------
        # Flow matching
        # --------------------------------------------------

        self.flow = FlowMatching()

        # ==================================================
        # Time conditioning
        # ==================================================

        self.time_embedding = (
            TimestepEmbedding(
                dim
            )
        )

        # ==================================================
        # Low-resolution conditioning
        # ==================================================

        self.condition_encoder = (
            nn.Sequential(
                nn.Conv2d(
                    3,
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
        )

        # ==================================================
        # Noisy HR input
        # ==================================================

        self.input_projection = (
            nn.Conv2d(
                3,
                dim,
                kernel_size=3,
                padding=1,
            )
        )

        # ==================================================
        # Local feature processing
        # ==================================================

        self.local_blocks = nn.Sequential(
            *[
                ConvFeatureBlock(
                    dim
                )
                for _ in range(
                    num_local_blocks
                )
            ]
        )

        # ==================================================
        # Learned patch embedding
        # ==================================================

        self.patch_embedding = (
            nn.Conv2d(
                dim,
                dim,
                kernel_size=patch_size,
                stride=patch_size,
            )
        )

        # ==================================================
        # Transformer
        # ==================================================

        self.transformer_blocks = (
            nn.ModuleList(
                [
                    TransformerBlock(
                        dim,
                        heads,
                    )
                    for _ in range(
                        num_transformer_blocks
                    )
                ]
            )
        )

        self.output_norm = (
            nn.LayerNorm(
                dim
            )
        )

        # ==================================================
        # Pixel reconstruction
        # ==================================================

        self.output_projection = (
            nn.Linear(
                dim,
                patch_size
                * patch_size
                * 3,
            )
        )

    # ======================================================
    # Forward diffusion
    # ======================================================

    def forward_diffusion(
        self,
        noisy_image,
        condition,
        timestep,
    ):
        """
        Predict flow velocity.

        noisy_image:
            [B, 3, HR_H, HR_W]

        condition:
            [B, 3, LR_H, LR_W]

        timestep:
            [B]

        Returns:

            [B, 3, HR_H, HR_W]
        """

        height = (
            noisy_image.shape[-2]
        )

        width = (
            noisy_image.shape[-1]
        )

        # --------------------------------------------------
        # Check image dimensions
        # --------------------------------------------------

        if height % self.patch_size != 0:

            raise ValueError(
                "HR image height must be "
                "divisible by patch_size."
            )

        if width % self.patch_size != 0:

            raise ValueError(
                "HR image width must be "
                "divisible by patch_size."
            )

        # ==================================================
        # Resize LR condition to HR
        # ==================================================

        condition = F.interpolate(
            condition,
            size=(
                height,
                width,
            ),
            mode="bicubic",
            align_corners=False,
        )

        # ==================================================
        # Encode LR condition
        # ==================================================

        condition_features = (
            self.condition_encoder(
                condition
            )
        )

        # ==================================================
        # Encode noisy HR image
        # ==================================================

        image_features = (
            self.input_projection(
                noisy_image
            )
        )

        # ==================================================
        # Time embedding
        # ==================================================

        time_features = (
            self.time_embedding(
                timestep
            )
        )

        time_features = (
            time_features[
                :,
                :,
                None,
                None,
            ]
        )

        # ==================================================
        # Fuse features
        # ==================================================

        features = (
            image_features
            + condition_features
            + time_features
        )

        # ==================================================
        # Local processing
        # ==================================================

        features = (
            self.local_blocks(
                features
            )
        )

        # ==================================================
        # Save original spatial size
        # ==================================================

        original_height = (
            features.shape[-2]
        )

        original_width = (
            features.shape[-1]
        )

        # ==================================================
        # Learned patch embedding
        # ==================================================

        features = (
            self.patch_embedding(
                features
            )
        )

        # ==================================================
        # Convert feature map to tokens
        # ==================================================

        tokens = features.flatten(
            2
        )

        tokens = tokens.transpose(
            1,
            2,
        )

        # Shape:

        # [B, tokens, dim]

        # For 128x128 with patch_size=4:

        # [B, 1024, 32]

        # ==================================================
        # Transformer
        # ==================================================

        for block in (
            self.transformer_blocks
        ):

            tokens = block(
                tokens
            )

        # ==================================================
        # Normalisation
        # ==================================================

        tokens = (
            self.output_norm(
                tokens
            )
        )

        # ==================================================
        # Project tokens to RGB patches
        # ==================================================

        tokens = (
            self.output_projection(
                tokens
            )
        )

        # Shape:

        # [B, tokens, 4*4*3]

        # ==================================================
        # Reconstruct image
        # ==================================================

        velocity = (
            self.unpatchify(
                tokens,
                original_height,
                original_width,
            )
        )

        return velocity

    # ======================================================
    # Unpatchify
    # ======================================================

    def unpatchify(
        self,
        x,
        height,
        width,
    ):
        """
        Convert RGB patch tokens back into an image.

        Input:

            [B, N, patch_size*patch_size*3]

        Output:

            [B, 3, H, W]
        """

        batch = x.shape[0]

        patch = (
            self.patch_size
        )

        expected_tokens = (
            (height // patch)
            * (width // patch)
        )

        if x.shape[1] != expected_tokens:

            raise ValueError(
                "Number of tokens does not "
                "match image dimensions."
            )

        x = x.reshape(
            batch,
            height // patch,
            width // patch,
            patch,
            patch,
            3,
        )

        x = x.permute(
            0,
            5,
            1,
            3,
            2,
            4,
        )

        x = x.reshape(
            batch,
            3,
            height,
            width,
        )

        return x

    # ======================================================
    # Public forward
    # ======================================================

    @torch.no_grad()
    def forward(
        self,
        input_image,
    ):
        """
        Super-resolve an image.

        Input:

            [B, 3, H, W]

        Output:

            [B, 3, scale*H, scale*W]
        """

        if input_image.ndim != 4:

            raise ValueError(
                "Expected input with shape "
                "[B, C, H, W]."
            )

        batch, channels, height, width = (
            input_image.shape
        )

        if channels != 3:

            raise ValueError(
                "Expected RGB input "
                "with 3 channels."
            )

        output_height = (
            height * self.scale
        )

        output_width = (
            width * self.scale
        )

        if (
            output_height
            % self.patch_size
            != 0
        ):

            raise ValueError(
                "Output height must be "
                "divisible by patch_size."
            )

        if (
            output_width
            % self.patch_size
            != 0
        ):

            raise ValueError(
                "Output width must be "
                "divisible by patch_size."
            )

        # ==================================================
        # Flow sampling
        # ==================================================

        output = self.flow.sample(
            model=self,
            condition=input_image,
            output_shape=(
                batch,
                3,
                output_height,
                output_width,
            ),
            steps=self.sampling_steps,
        )

        # ==================================================
        # Clamp image
        # ==================================================

        output = torch.clamp(
            output,
            0.0,
            1.0,
        )

        return output