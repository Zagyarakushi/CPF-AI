import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class LowLightDataset(Dataset):
    """
    LOLv2 paired low-light / normal-light dataset.

    Expected directory structure:

        dataset/
            └── Real_captured/
                ├── Train/
                │   ├── Low/
                │   │   ├── low00001.png
                │   │   └── ...
                │   └── Normal/
                │       ├── normal00001.png
                │       └── ...
                │
                └── Test/
                    ├── Low/
                    │   ├── low00690.png
                    │   └── ...
                    └── Normal/
                        ├── normal00690.png
                        └── ...

    Pairing:

        low00690.png
            ↓
        normal00690.png

    Training:
        Use patch_size=256 and random_crop=True.

    Evaluation:
        Use patch_size=None and random_crop=False.

        This preserves the original image resolution.
    """

    def __init__(
        self,
        low_dir,
        normal_dir,
        patch_size=256,
        augment=False,
        random_crop=True,
        full_resolution=False,
    ):

        self.low_dir = low_dir
        self.normal_dir = normal_dir

        self.patch_size = patch_size
        self.augment = augment
        self.random_crop = random_crop
        self.full_resolution = full_resolution

        # --------------------------------------------------
        # Valid image extensions
        # --------------------------------------------------

        valid_extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff",
        )

        # --------------------------------------------------
        # Check directories
        # --------------------------------------------------

        if not os.path.isdir(self.low_dir):

            raise FileNotFoundError(
                f"Low-light directory not found:\n" f"{self.low_dir}"
            )

        if not os.path.isdir(self.normal_dir):

            raise FileNotFoundError(
                f"Normal-light directory not found:\n" f"{self.normal_dir}"
            )

        # --------------------------------------------------
        # Find low-light images
        # --------------------------------------------------

        low_files = sorted(
            f for f in os.listdir(self.low_dir) if f.lower().endswith(valid_extensions)
        )

        if not low_files:

            raise RuntimeError(f"No image files found in:\n" f"{self.low_dir}")

        # --------------------------------------------------
        # Build low/normal pairs
        # --------------------------------------------------

        self.pairs = []

        for low_name in low_files:

            stem, extension = os.path.splitext(low_name)

            # --------------------------------------------------
            # LOLv2 naming:
            #
            # low00690.png
            #
            # becomes:
            #
            # normal00690.png
            # --------------------------------------------------

            if not stem.startswith("low"):

                raise ValueError(
                    f"Unexpected LOLv2 filename:\n"
                    f"{low_name}\n\n"
                    f"Expected filenames such as:\n"
                    f"low00690.png"
                )

            normal_stem = "normal" + stem[len("low") :]

            normal_name = normal_stem + extension

            low_path = os.path.join(
                self.low_dir,
                low_name,
            )

            normal_path = os.path.join(
                self.normal_dir,
                normal_name,
            )

            # --------------------------------------------------
            # Verify normal image exists
            # --------------------------------------------------

            if not os.path.isfile(normal_path):

                raise FileNotFoundError(
                    "Missing paired normal image:\n\n"
                    f"Low:\n"
                    f"  {low_path}\n\n"
                    f"Expected normal:\n"
                    f"  {normal_path}"
                )

            self.pairs.append(
                (
                    low_name,
                    normal_name,
                )
            )

        # --------------------------------------------------
        # Tensor conversion
        # --------------------------------------------------

        self.to_tensor = transforms.ToTensor()

        print(f"Loaded {len(self.pairs)} paired images")

        if self.full_resolution:

            print("Evaluation mode: " "full-resolution images")

        else:

            print(f"Patch size: " f"{self.patch_size}x{self.patch_size}")

    # ======================================================
    # Dataset length
    # ======================================================

    def __len__(self):

        return len(self.pairs)

    # ======================================================
    # Random / centre crop
    # ======================================================

    def crop_pair(
        self,
        low,
        normal,
    ):

        # --------------------------------------------------
        # Verify dimensions
        # --------------------------------------------------

        if low.size != normal.size:

            raise ValueError(
                "Low and normal images have "
                "different dimensions:\n"
                f"Low:    {low.size}\n"
                f"Normal: {normal.size}"
            )

        # --------------------------------------------------
        # Full-resolution mode
        # --------------------------------------------------

        if self.full_resolution:

            return low, normal

        # --------------------------------------------------
        # No patch size
        # --------------------------------------------------

        if self.patch_size is None:

            return low, normal

        width, height = low.size

        # --------------------------------------------------
        # Image smaller than patch
        # --------------------------------------------------

        if width < self.patch_size or height < self.patch_size:

            low = low.resize(
                (
                    self.patch_size,
                    self.patch_size,
                ),
                Image.Resampling.BICUBIC,
            )

            normal = normal.resize(
                (
                    self.patch_size,
                    self.patch_size,
                ),
                Image.Resampling.BICUBIC,
            )

            return low, normal

        # --------------------------------------------------
        # Random crop
        # --------------------------------------------------

        if self.random_crop:

            x = random.randint(
                0,
                width - self.patch_size,
            )

            y = random.randint(
                0,
                height - self.patch_size,
            )

        # --------------------------------------------------
        # Centre crop
        # --------------------------------------------------

        else:

            x = (width - self.patch_size) // 2

            y = (height - self.patch_size) // 2

        # --------------------------------------------------
        # Crop both identically
        # --------------------------------------------------

        box = (
            x,
            y,
            x + self.patch_size,
            y + self.patch_size,
        )

        low = low.crop(box)

        normal = normal.crop(box)

        return low, normal

    # ======================================================
    # Paired augmentation
    # ======================================================

    def augment_pair(
        self,
        low,
        normal,
    ):

        # --------------------------------------------------
        # Horizontal flip
        # --------------------------------------------------

        if random.random() > 0.5:

            low = low.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            normal = normal.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        # --------------------------------------------------
        # Vertical flip
        # --------------------------------------------------

        if random.random() > 0.5:

            low = low.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

            normal = normal.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        return low, normal

    # ======================================================
    # Get item
    # ======================================================

    def __getitem__(self, idx):

        low_name, normal_name = self.pairs[idx]

        # --------------------------------------------------
        # Paths
        # --------------------------------------------------

        low_path = os.path.join(
            self.low_dir,
            low_name,
        )

        normal_path = os.path.join(
            self.normal_dir,
            normal_name,
        )

        # --------------------------------------------------
        # Load images
        # --------------------------------------------------

        low = Image.open(low_path).convert("RGB")

        normal = Image.open(normal_path).convert("RGB")

        # --------------------------------------------------
        # Crop
        # --------------------------------------------------

        low, normal = self.crop_pair(
            low,
            normal,
        )

        # --------------------------------------------------
        # Augmentation
        # --------------------------------------------------

        if self.augment:

            low, normal = self.augment_pair(
                low,
                normal,
            )

        # --------------------------------------------------
        # Convert to tensors
        # --------------------------------------------------

        low = self.to_tensor(low)

        normal = self.to_tensor(normal)

        return low, normal
