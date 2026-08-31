import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Vision 3D Core
# ============================================================

class Vision3DCore(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, channels),
            nn.GELU(),

            nn.Conv3d(channels, channels, kernel_size=1)
        )

    def forward(self, z_stack):
        return self.conv(z_stack)


# ============================================================
# Symbolic -> Vision
# ============================================================

class SymbolicToVision(nn.Module):

    def __init__(self, z_h_dim, channels):
        super().__init__()

        self.to_scale_shift = nn.Linear(z_h_dim, channels * 2)

    def forward(self, z_stack, z_h):

        B, C, K, H, W = z_stack.shape
        scale, shift = self.to_scale_shift(z_h).chunk(
            2,
            dim=-1
        )

        scale = scale.view(B, C, 1, 1, 1)
        shift = shift.view(B, C, 1, 1, 1)

        return z_stack * (1 + scale) + shift


# ============================================================
# Image Encoder
# ============================================================

class ImageEncoder(nn.Module):

    def __init__(self, in_ch=3, base_ch=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),

            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.GELU()
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# Vision -> Symbolic
# ============================================================

class VisionToSymbolic(nn.Module):
    def __init__(self, channels, z_h_dim):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.linear = nn.Linear(
            channels,
            z_h_dim
        )

    def forward(self, z_stack):
        x = self.pool(z_stack)
        x = x.flatten(1)
        return self.linear(x)

class RefinementDecoder(nn.Module):

    def __init__(
        self,
        latent_channels,
        image_channels=3,
        hidden_channels=32
    ):

        super().__init__()

        # Initial clean image
        self.image_proj = nn.Conv2d(
            image_channels,
            hidden_channels,
            kernel_size=3,
            padding=1
        )

        # VTRM features
        self.latent_proj = nn.Conv2d(
            latent_channels,
            hidden_channels,
            kernel_size=3,
            padding=1
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(
                hidden_channels * 2,
                hidden_channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(4, hidden_channels),
            nn.GELU()
        )

        self.refine1 = RefinementBlock(
            hidden_channels
        )

        self.refine2 = RefinementBlock(
            hidden_channels
        )

        self.refine3 = RefinementBlock(
            hidden_channels
        )

        # Predict only the correction
        self.output = nn.Conv2d(
            hidden_channels,
            image_channels,
            kernel_size=1,
            padding=0
        )

    def forward(
        self,
        initial_clean,
        latent
    ):

        image_features = self.image_proj(
            initial_clean
        )

        latent_features = self.latent_proj(
            latent
        )

        x = torch.cat(
            [
                image_features,
                latent_features
            ],
            dim=1
        )

        x = self.fusion(x)

        x = self.refine1(x)
        x = self.refine2(x)
        x = self.refine3(x)

        correction = self.output(x)

        return correction

class RefinementBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                padding=0
            ),
            nn.GroupNorm(4, channels),
            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                padding=0
            ),
            nn.GroupNorm(4, channels)
        )

    def forward(self, x):

        return F.gelu(
            x + self.block(x)
        )

# ============================================================
# Vision-TRM Denoiser
# ============================================================

class ImageVisionTRMDenoiser(nn.Module):
    def __init__( self, in_ch=5, target_ch=3, extrapolated_ch=32, kernel_size=512, K=5):
        super().__init__()

        self.K = K
        self.latent_simbolic_dim = kernel_size * 2
      
        self.image_encoder = ImageEncoder(
            in_ch=in_ch,
            base_ch=extrapolated_ch
        )
        self.vision_core = Vision3DCore(
            extrapolated_ch
        )
        self.sym_to_vis = SymbolicToVision(
            z_h_dim=self.latent_simbolic_dim,
            channels=extrapolated_ch
        )
        self.vis_to_sym = VisionToSymbolic(
            channels=extrapolated_ch,
            z_h_dim=self.latent_simbolic_dim
        )
        self.gru = nn.GRUCell(
            self.latent_simbolic_dim,
            self.latent_simbolic_dim
        )
        self.head = nn.Conv2d(
            extrapolated_ch,
            target_ch,
            kernel_size=1,
            padding=0
        )

        self.decoder = RefinementDecoder(
            latent_channels=extrapolated_ch,
            image_channels=target_ch,
            hidden_channels=extrapolated_ch
        )

    def forward(self, img):
        B = img.size(0)
        device = img.device
        z0 = self.image_encoder(img)
        z_stack = z0.unsqueeze(2)
        z_stack = z_stack.repeat(1, 1, self.K, 1, 1)
        z_h = torch.zeros(
            B,
            self.gru.hidden_size,
            device=device,
            dtype=z0.dtype
        )
        for _ in range(self.K):
            z_stack = self.sym_to_vis(z_stack, z_h)
            z_stack = (z_stack + self.vision_core(z_stack))
            v = self.vis_to_sym(z_stack)
            z_h = self.gru(v, z_h)

        z = z_stack.mean(dim=2)
        noise = self.head(z)
        initial_clean = img - noise
        correction = self.decoder(
            initial_clean,
            z
        )

        clean = initial_clean + correction
        return clean, initial_clean, noise, correction