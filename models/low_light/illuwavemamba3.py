import torch
import torch.nn.functional as F
from torch import nn

from models.low_light.detail_enhancement import DetailEnhancement
from models.low_light.fusion_block import FrequencyFusion
from models.low_light.illumination import IlluminationEstimator
from models.low_light.mamba_block import Mamba3Block
from models.low_light.wavelet import DWT, IWT

# ==========================================================
# WaveMamba3 Low Light Network
# ==========================================================


class IlluWaveMamba3(nn.Module):

    def __init__(self, dim=64, num_mamba_blocks=4):

        super().__init__()

        # --------------------------
        # Illumination
        # --------------------------

        self.illumination = IlluminationEstimator(dim)

        self.illum_proj = nn.Conv2d(dim, dim, 1)

        # --------------------------
        # Wavelet
        # --------------------------

        self.dwt = DWT()
        self.iwt = IWT()

        # --------------------------
        # Input projection
        # --------------------------

        self.input_proj = nn.Conv2d(3, dim, 3, 1, 1)

        # --------------------------
        # HF enhancement
        # --------------------------

        self.hf_enhance = DetailEnhancement(dim)

        # --------------------------
        # Frequency fusion
        # --------------------------

        self.frequency_fusion = FrequencyFusion(dim)

        # --------------------------
        # Mamba3
        # --------------------------

        self.mamba = nn.Sequential(*[Mamba3Block(dim) for _ in range(num_mamba_blocks)])

        # ==================================================
        # Residual wavelet prediction
        # ==================================================
        #
        # Predict:
        #
        # ΔLL
        # ΔHL
        # ΔLH
        # ΔHH
        #
        # instead of replacing wavelets
        #

        self.wavelet_residual = nn.Conv2d(dim, dim * 4, 3, 1, 1)

        # --------------------------
        # Output
        # --------------------------

        self.output_proj = nn.Conv2d(dim, 3, 3, 1, 1)

    def forward(self, x):

        identity = x

        # ==================================================
        # Illumination estimation
        # ==================================================

        illum_feat, illum_map = self.illumination(x)

        # ==================================================
        # Feature extraction
        # ==================================================

        feat = self.input_proj(x)

        # ==================================================
        # Wavelet decomposition
        # ==================================================

        LL, HL, LH, HH = self.dwt(feat)

        # Keep original wavelets
        #
        # They will receive residual corrections later

        orig_LL = LL
        orig_HL = HL
        orig_LH = LH
        orig_HH = HH

        # ==================================================
        # High frequency branch
        # ==================================================

        HF = torch.cat([HL, LH, HH], dim=1)

        # ==================================================
        # Illumination guidance
        # ==================================================

        illum_feat = F.interpolate(
            illum_feat, size=LL.shape[-2:], mode="bilinear", align_corners=False
        )

        illum_map = F.interpolate(
            illum_map, size=LL.shape[-2:], mode="bilinear", align_corners=False
        )

        LL = LL + self.illum_proj(illum_feat)

        LL = LL * (1 + illum_map)

        # ==================================================
        # Detail enhancement
        # ==================================================

        HF = self.hf_enhance(HF)

        # ==================================================
        # Frequency fusion
        # ==================================================

        x = self.frequency_fusion(LL, HF)

        # ==================================================
        # Mamba global modelling
        # ==================================================

        x = self.mamba(x)

        # ==================================================
        # Predict wavelet corrections
        # ==================================================

        delta_wave = self.wavelet_residual(x)

        delta_LL, delta_HL, delta_LH, delta_HH = torch.chunk(delta_wave, 4, dim=1)

        # ==================================================
        # Residual wavelet reconstruction
        # ==================================================

        LL = orig_LL + delta_LL

        HL = orig_HL + delta_HL

        LH = orig_LH + delta_LH

        HH = orig_HH + delta_HH

        wavelet = torch.cat([LL, HL, LH, HH], dim=1)

        # ==================================================
        # Inverse wavelet
        # ==================================================

        recon = self.iwt(wavelet)

        # ==================================================
        # RGB reconstruction
        # ==================================================

        out = self.output_proj(recon)

        return out + identity
