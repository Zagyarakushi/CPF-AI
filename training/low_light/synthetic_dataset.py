import random

import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset


class SyntheticLowLightDataset(Dataset):
    """
    Temporary dataset for testing.

    Generates:
        high light image
        low light degraded image

    Later replace with SID/ELD loader.
    """

    def __init__(self, size=100, image_size=256, augment=True):

        self.size = size
        self.image_size = image_size
        self.augment = augment

    def __len__(self):

        return self.size

    def create_high_image(self):
        """
        Simulates a normal exposure image.

        Range:
            0-1
        """

        return torch.rand(3, self.image_size, self.image_size)

    def create_low_image(self, high):
        """
        Simulates low-light degradation.

        Effects:
        - brightness reduction
        - noise
        - gamma shift
        """

        # darken image

        low = high * random.uniform(0.05, 0.3)

        # gamma

        gamma = random.uniform(1.5, 3.0)

        low = low**gamma

        # sensor noise

        noise = torch.randn_like(low) * 0.03

        low = low + noise

        return torch.clamp(low, 0, 1)

    def augment_pair(self, low, high):

        if random.random() > 0.5:

            low = TF.hflip(low)
            high = TF.hflip(high)

        if random.random() > 0.5:

            low = TF.vflip(low)
            high = TF.vflip(high)

        return low, high

    def __getitem__(self, idx):

        high = self.create_high_image()

        low = self.create_low_image(high)

        if self.augment:

            low, high = self.augment_pair(low, high)

        return low, high
