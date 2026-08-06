import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class LowLightDataset(Dataset):

    def __init__(self, low_dir, high_dir, patch_size=256, augment=True):

        self.low_dir = low_dir
        self.high_dir = high_dir

        self.files = sorted(os.listdir(low_dir))

        self.patch_size = patch_size
        self.augment = augment

        self.to_tensor = transforms.ToTensor()

    def __len__(self):

        return len(self.files)

    def crop_pair(self, low, high):

        w, h = low.size

        if w < self.patch_size or h < self.patch_size:

            low = low.resize((self.patch_size, self.patch_size))

            high = high.resize((self.patch_size, self.patch_size))

            return low, high

        x = random.randint(0, w - self.patch_size)

        y = random.randint(0, h - self.patch_size)

        box = (x, y, x + self.patch_size, y + self.patch_size)

        return (low.crop(box), high.crop(box))

    def augment_pair(self, low, high):

        if random.random() > 0.5:

            low = low.transpose(Image.FLIP_LEFT_RIGHT)

            high = high.transpose(Image.FLIP_LEFT_RIGHT)

        if random.random() > 0.5:

            low = low.transpose(Image.FLIP_TOP_BOTTOM)

            high = high.transpose(Image.FLIP_TOP_BOTTOM)

        return low, high

    def __getitem__(self, idx):

        name = self.files[idx]

        low = Image.open(os.path.join(self.low_dir, name)).convert("RGB")

        high = Image.open(os.path.join(self.high_dir, name)).convert("RGB")

        low, high = self.crop_pair(low, high)

        if self.augment:

            low, high = self.augment_pair(low, high)

        low = self.to_tensor(low)

        high = self.to_tensor(high)

        return low, high
