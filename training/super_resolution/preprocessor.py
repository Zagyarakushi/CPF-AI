import random

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class SuperResolutionDataset(Dataset):
    """
    Single-image super-resolution dataset.

    A high-resolution image is used to create
    a paired low-resolution / high-resolution
    training example.

    Example:

        Original image
                |
                v
          Random HR crop
             128x128
                |
          +-----+-----+
          |           |
          v           v
         HIGH       Bicubic
        128x128        |
                       v
                      LOW
                     64x64

    With:
        patch_size=64
        scale=2

    the model receives a 64x64 image and
    learns to reconstruct the corresponding
    128x128 image.
    """

    def __init__(
        self,
        image_paths,
        patch_size=64,
        scale=2,
        augment=False,
        random_crop=True,
    ):

        self.image_paths = image_paths

        self.patch_size = patch_size

        self.scale = scale

        self.augment = augment

        self.random_crop = random_crop

        # --------------------------------------------------
        # Validate settings
        # --------------------------------------------------

        if patch_size <= 0:

            raise ValueError(
                "patch_size must be greater than zero."
            )

        if scale not in (2, 4, 8):

            raise ValueError(
                "scale must be 2, 4 or 8."
            )

        if not self.image_paths:

            raise RuntimeError(
                "No image paths were provided."
            )

        # --------------------------------------------------
        # Tensor conversion
        # --------------------------------------------------

        self.to_tensor = transforms.ToTensor()

        print(
            f"Loaded {len(self.image_paths)} "
            f"images"
        )

        print(
            f"LR patch size: "
            f"{self.patch_size}x{self.patch_size}"
        )

        print(
            f"HR patch size: "
            f"{self.patch_size * self.scale}x"
            f"{self.patch_size * self.scale}"
        )

        print(
            f"Scale factor: {self.scale}x"
        )

    # ======================================================
    # Dataset length
    # ======================================================

    def __len__(self):

        return len(self.image_paths)

    # ======================================================
    # Crop image
    # ======================================================

    def crop_image(
        self,
        image,
    ):

        hr_size = (
            self.patch_size
            * self.scale
        )

        width, height = image.size

        # --------------------------------------------------
        # Image smaller than required HR patch
        # --------------------------------------------------

        if (
            width < hr_size
            or height < hr_size
        ):

            image = image.resize(
                (
                    hr_size,
                    hr_size,
                ),
                Image.Resampling.BICUBIC,
            )

            return image

        # --------------------------------------------------
        # Random crop
        # --------------------------------------------------

        if self.random_crop:

            x = random.randint(
                0,
                width - hr_size,
            )

            y = random.randint(
                0,
                height - hr_size,
            )

        # --------------------------------------------------
        # Centre crop
        # --------------------------------------------------

        else:

            x = (
                width - hr_size
            ) // 2

            y = (
                height - hr_size
            ) // 2

        # --------------------------------------------------
        # Crop
        # --------------------------------------------------

        return image.crop(
            (
                x,
                y,
                x + hr_size,
                y + hr_size,
            )
        )

    # ======================================================
    # Augmentation
    # ======================================================

    def augment_image(
        self,
        image,
    ):

        # --------------------------------------------------
        # Horizontal flip
        # --------------------------------------------------

        if random.random() > 0.5:

            image = image.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        # --------------------------------------------------
        # Vertical flip
        # --------------------------------------------------

        if random.random() > 0.5:

            image = image.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

        return image

    # ======================================================
    # Get item
    # ======================================================

    def __getitem__(
        self,
        idx,
    ):

        image_path = self.image_paths[idx]

        # --------------------------------------------------
        # Load image
        # --------------------------------------------------

        image = Image.open(
            image_path
        ).convert("RGB")

        # --------------------------------------------------
        # Crop
        # --------------------------------------------------

        image = self.crop_image(
            image
        )

        # --------------------------------------------------
        # Augmentation
        # --------------------------------------------------

        if self.augment:

            image = self.augment_image(
                image
            )

        # --------------------------------------------------
        # Convert HR image to tensor
        # --------------------------------------------------

        high = self.to_tensor(
            image
        )

        # --------------------------------------------------
        # Create LR image
        # --------------------------------------------------

        low = F.interpolate(
            high.unsqueeze(0),
            size=(
                self.patch_size,
                self.patch_size,
            ),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0)

        return low, high