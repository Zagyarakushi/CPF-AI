import torch
import torch.nn.functional as F
from torch import nn

from models.low_light.detail_enhancement import DetailEnhancement
from models.low_light.fusion_block import FrequencyFusion
from models.low_light.illumination import IlluminationEstimator
from models.low_light.mamba_block import Mamba3Block
from models.low_light.wavelet import DWT, IWT


class IlluWaveMamba3(nn.Module):

    def __init__(
        self,
        dim=64,
        num_mamba_blocks=2,
    ):
        super().__init__()

        # ==================================================
        # Illumination estimation
        # ==================================================

        self.illumination = IlluminationEstimator(dim)

        self.illum_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
        )

        self.illum_gate = nn.Sequential(
            nn.Conv2d(
                dim + 1,
                dim,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                dim,
                kernel_size=1,
            ),
            nn.Sigmoid(),
        )

        # ==================================================
        # Wavelet
        # ==================================================

        self.dwt = DWT()
        self.iwt = IWT()

        # ==================================================
        # Input projection
        # ==================================================

        self.input_proj = nn.Conv2d(
            3,
            dim,
            kernel_size=3,
            padding=1,
        )

        # ==================================================
        # High-frequency processing
        # ==================================================

        self.hf_enhance = DetailEnhancement(dim)

        # ==================================================
        # High-frequency gate
        # ==================================================

        self.detail_gate = nn.Sequential(
            nn.Conv2d(
                dim * 4,
                dim,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                dim * 3,
                kernel_size=1,
            ),
            nn.Sigmoid(),
        )

        # ==================================================
        # Frequency fusion
        # ==================================================

        self.frequency_fusion = FrequencyFusion(dim)

        # ==================================================
        # Mamba
        # ==================================================

        self.mamba = nn.Sequential(
            *[
                Mamba3Block(dim)
                for _ in range(num_mamba_blocks)
            ]
        )

        # ==================================================
        # Wavelet residual
        # ==================================================

        self.wavelet_residual = nn.Conv2d(
            dim,
            dim * 4,
            kernel_size=3,
            padding=1,
        )

        # Start residual prediction very small.
        nn.init.zeros_(self.wavelet_residual.weight)
        nn.init.zeros_(self.wavelet_residual.bias)

        # ==================================================
        # Reconstruct feature representation
        # ==================================================

        self.feature_refine = nn.Sequential(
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

        # ==================================================
        # RGB output
        # ==================================================

        self.output_proj = nn.Sequential(
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                3,
                kernel_size=3,
                padding=1,
            ),
        )

        # ==================================================
        # Direct RGB residual branch
        #
        # Helps preserve colour information from the
        # original image instead of forcing everything
        # through the wavelet feature representation.
        # ==================================================

        self.rgb_residual = nn.Conv2d(
            3,
            3,
            kernel_size=3,
            padding=1,
        )

        nn.init.zeros_(self.rgb_residual.weight)
        nn.init.zeros_(self.rgb_residual.bias)

        # ==================================================
        # conservative residual scale
        # ==================================================

        self.res_scale = nn.Parameter(
            torch.tensor(0.1)
        )

    # ======================================================
    # Forward
    # ======================================================

    def forward(self, input_image):

        identity = input_image

        # ==================================================
        # 1. Illumination estimation
        # ==================================================

        illum_feat, illum_map = self.illumination(
            input_image
        )

        # ==================================================
        # 2. Feature extraction
        # ==================================================

        feat = self.input_proj(input_image)

        # ==================================================
        # 3. Wavelet decomposition
        # ==================================================

        LL, HL, LH, HH = self.dwt(feat)

        original_LL = LL
        original_HL = HL
        original_LH = LH
        original_HH = HH

        # ==================================================
        # 4. Match illumination resolution
        # ==================================================

        illum_feat = F.interpolate(
            illum_feat,
            size=LL.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        illum_map = F.interpolate(
            illum_map,
            size=LL.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # Keep illumination map in a sensible range.
        illum_map = torch.clamp(
            illum_map,
            0.0,
            1.0,
        )

        # ==================================================
        # 5. Illumination-guided LL enhancement
        # ==================================================

        projected_illum = self.illum_proj(
            illum_feat
        )

        illum_gate_input = torch.cat(
            [
                illum_feat,
                illum_map,
            ],
            dim=1,
        )

        illum_gate = self.illum_gate(
            illum_gate_input
        )

        # Much more conservative than directly multiplying LL.
        #
        # 0.1 prevents illumination estimation from
        # destroying the original low-frequency information.

        LL = LL + (
            0.1
            * projected_illum
            * illum_gate
            * illum_map
        )

        # ==================================================
        # 6. High-frequency representation
        # ==================================================

        HF = torch.cat(
            [
                HL,
                LH,
                HH,
            ],
            dim=1,
        )

        # ==================================================
        # 7. Illumination-conditioned HF gating
        # ==================================================

        gate_input = torch.cat(
            [
                HF,
                illum_feat,
            ],
            dim=1,
        )

        detail_gate = self.detail_gate(
            gate_input
        )

        # Preserve original detail.
        #
        # Gate is approximately:
        #
        # 0.5 -> 1.5
        #
        # rather than:
        #
        # 0 -> 1

        HF = HF * (
            0.75 + 0.5 * detail_gate
        )

        # ==================================================
        # 8. High-frequency enhancement
        # ==================================================

        HF = self.hf_enhance(HF)

        # ==================================================
        # 9. Frequency fusion
        # ==================================================

        fused = self.frequency_fusion(
            LL,
            HF,
        )

        # ==================================================
        # 10. Mamba
        # ==================================================

        features = self.mamba(fused)

        # ==================================================
        # 11. Wavelet residual prediction
        # ==================================================

        delta_wave = self.wavelet_residual(
            features
        )

        delta_LL, delta_HL, delta_LH, delta_HH = torch.chunk(
            delta_wave,
            chunks=4,
            dim=1,
        )

        # Keep wavelet modifications bounded.

        delta_LL = 0.1 * torch.tanh(delta_LL)
        delta_HL = 0.1 * torch.tanh(delta_HL)
        delta_LH = 0.1 * torch.tanh(delta_LH)
        delta_HH = 0.1 * torch.tanh(delta_HH)

        # ==================================================
        # 12. Residual wavelet reconstruction
        # ==================================================

        LL = original_LL + delta_LL
        HL = original_HL + delta_HL
        LH = original_LH + delta_LH
        HH = original_HH + delta_HH

        # ==================================================
        # 13. IWT
        # ==================================================

        wavelet = torch.cat(
            [
                LL,
                HL,
                LH,
                HH,
            ],
            dim=1,
        )

        recon = self.iwt(wavelet)

        # ==================================================
        # 14. Feature refinement
        # ==================================================

        recon = self.feature_refine(
            recon
        )

        # ==================================================
        # 15. RGB residual
        # ==================================================

        residual = self.output_proj(
            recon
        )

        # Direct RGB residual helps preserve colour.
        direct_residual = self.rgb_residual(
            identity
        )

        residual = (
            residual
            + direct_residual
        )

        # ==================================================
        # 16. Global residual
        # ==================================================

        output = identity + (
            self.res_scale * residual
        )

        # # ==================================================
        # # 17. Valid RGB range
        # # ==================================================

        # output = torch.clamp(
        #     output,
        #     0.0,
        #     1.0,
        # )

        return output