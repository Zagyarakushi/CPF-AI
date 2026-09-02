import torch
from PIL import Image

from training.low_light.preprocessor import LowLightDataset


def test_dataset_loading(tmp_path):

    low = tmp_path / "low"

    high = tmp_path / "high"

    low.mkdir()
    high.mkdir()

    img = Image.new("RGB", (256, 256))

    img.save(low / "low001.png")

    img.save(high / "normal001.png")

    dataset = LowLightDataset(str(low), str(high), patch_size=128)

    x, y = dataset[0]

    assert isinstance(x, torch.Tensor)

    assert x.shape == (3, 128, 128)

    assert y.shape == x.shape
