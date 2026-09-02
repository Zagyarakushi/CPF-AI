import torch

from training.low_light.synthetic_dataset import SyntheticLowLightDataset


def test_dataset_length():

    dataset = SyntheticLowLightDataset(size=10, image_size=256)

    assert len(dataset) == 10


def test_dataset_output_shape():

    dataset = SyntheticLowLightDataset(size=1, image_size=256, augment=False)

    low, high = dataset[0]

    assert isinstance(low, torch.Tensor)
    assert isinstance(high, torch.Tensor)

    assert low.shape == (3, 256, 256)

    assert high.shape == low.shape


def test_dataset_value_range():

    dataset = SyntheticLowLightDataset(size=5, image_size=64, augment=False)

    low, high = dataset[0]

    assert torch.min(low) >= 0
    assert torch.max(low) <= 1

    assert torch.min(high) >= 0
    assert torch.max(high) <= 1


def test_low_light_is_darker():

    dataset = SyntheticLowLightDataset(size=10, image_size=64, augment=False)

    for _ in range(10):

        low, high = dataset[0]

        assert low.mean() < high.mean()


def test_augmentation_keeps_shape():

    dataset = SyntheticLowLightDataset(size=5, image_size=128, augment=True)

    low, high = dataset[0]

    assert low.shape == (3, 128, 128)

    assert high.shape == low.shape
