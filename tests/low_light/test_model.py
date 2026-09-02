import torch

from models.low_light.illuwavemamba3 import IlluWaveMamba3


def test_full_model_forward():

    model = IlluWaveMamba3(dim=32, num_mamba_blocks=1)

    model.eval()

    x = torch.randn(1, 3, 128, 128)

    with torch.no_grad():

        y = model(x)

    assert y.shape == x.shape
