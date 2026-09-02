import torch

from models.low_light.detail_enhancement import DetailEnhancement
from models.low_light.fusion_block import FrequencyFusion
from models.low_light.illumination import IlluminationEstimator


def test_illumination():

    model = IlluminationEstimator(32)

    x = torch.randn(2, 3, 128, 128)

    feat, illum = model(x)

    assert feat.shape == (2, 32, 128, 128)

    assert illum.shape == (2, 1, 128, 128)


def test_detail_enhancement():

    model = DetailEnhancement(32)

    x = torch.randn(2, 96, 64, 64)

    y = model(x)

    assert y.shape == (2, 32, 64, 64)


def test_frequency_fusion():

    model = FrequencyFusion(32)

    ll = torch.randn(2, 32, 64, 64)

    hf = torch.randn(2, 32, 64, 64)

    y = model(ll, hf)

    assert y.shape == ll.shape
