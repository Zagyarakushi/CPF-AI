import torch

from models.low_light.wavelet import DWT, IWT


def test_dwt_output_shapes():

    x = torch.randn(2, 64, 128, 128)

    dwt = DWT()

    LL, HL, LH, HH = dwt(x)

    assert LL.shape == (2, 64, 64, 64)

    assert HL.shape == LL.shape
    assert LH.shape == LL.shape
    assert HH.shape == LL.shape


def test_iwt_reconstruction_shape():

    x = torch.randn(1, 64, 64, 64)

    dwt = DWT()
    iwt = IWT()

    bands = dwt(x)

    wave = torch.cat(bands, dim=1)

    output = iwt(wave)

    assert output.shape == x.shape
