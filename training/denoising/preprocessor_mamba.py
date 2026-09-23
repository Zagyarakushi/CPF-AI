import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch

class NoisyDataset(Dataset):
    """
    SIDD paired noisy / ground-truth dataset.

    Expected SIDD structure:

        dataset/
            SIDD_Small_sRGB_Only/
                Data/
                    ├── 0001_...
                    │   ├── NOISY_SRGB_010.PNG
                    │   └── GT_SRGB_010.PNG
                    │
                    ├── 0002_...
                    │   ├── NOISY_SRGB_010.PNG
                    │   └── GT_SRGB_010.PNG
                    │
                    └── ...

    The dataset recursively searches for directories containing:

        NOISY_SRGB_010.PNG
        GT_SRGB_010.PNG

    Pairing:

        NOISY_SRGB_010.PNG
            ↓
        GT_SRGB_010.PNG

    The noisy image is returned as the input and the
    ground-truth image is returned as the target.

    Training:
        patch_size=256
        random_crop=True
        augment=True

    Evaluation:
        patch_size=None
        random_crop=False
        full_resolution=True
    """

    def __init__(
        self,
        root_dir,
        patch_size=256,
        augment=False,
        random_crop=True,
        full_resolution=False,
        noise=False,
    ):

        self.root_dir = root_dir

        self.patch_size = patch_size
        self.augment = augment
        self.random_crop = random_crop
        self.full_resolution = full_resolution
        self.noise = noise
        self.noise_strength = 0.75

        # --------------------------------------------------
        # SIDD filenames
        # --------------------------------------------------

        self.noisy_filename = "GT_SRGB_010.PNG"
        self.ground_truth_filename = "GT_SRGB_010.PNG"

        # --------------------------------------------------
        # Check root directory
        # --------------------------------------------------

        if not os.path.isdir(self.root_dir):

            raise FileNotFoundError(
                f"SIDD dataset directory not found:\n"
                f"{self.root_dir}"
            )

        # --------------------------------------------------
        # Find SIDD scene directories recursively
        # --------------------------------------------------

        scenes = []

        for current_root, dirs, files in os.walk(self.root_dir):

            # A directory is considered an SIDD scene only
            # when it contains both paired images.

            if (
                self.noisy_filename in files
                and self.ground_truth_filename in files
            ):

                scenes.append(current_root)

        scenes = sorted(scenes)

        # --------------------------------------------------
        # Check that scenes were found
        # --------------------------------------------------

        if not scenes:

            raise RuntimeError(
                "No SIDD scene directories found.\n\n"
                f"Search root:\n"
                f"  {self.root_dir}\n\n"
                "Expected directories containing:\n"
                f"  {self.noisy_filename}\n"
                f"  {self.ground_truth_filename}"
            )

        # --------------------------------------------------
        # Build noisy / ground-truth pairs
        # --------------------------------------------------

        self.pairs = []

        for scene_dir in scenes:

            noisy_path = os.path.join(
                scene_dir,
                self.noisy_filename,
            )

            ground_truth_path = os.path.join(
                scene_dir,
                self.ground_truth_filename,
            )

            # --------------------------------------------------
            # Extra safety checks
            # --------------------------------------------------

            if not os.path.isfile(noisy_path):

                raise FileNotFoundError(
                    "Missing SIDD noisy image:\n"
                    f"{noisy_path}"
                )

            if not os.path.isfile(ground_truth_path):

                raise FileNotFoundError(
                    "Missing SIDD ground-truth image:\n"
                    f"{ground_truth_path}"
                )

            self.pairs.append(
                (
                    noisy_path,
                    ground_truth_path,
                )
            )

        # --------------------------------------------------
        # Tensor conversion
        # --------------------------------------------------

        self.to_tensor = transforms.ToTensor()

        # --------------------------------------------------
        # Information
        # --------------------------------------------------

        print(
            f"Loaded {len(self.pairs)} paired SIDD images"
        )

        if self.full_resolution:

            print(
                "Evaluation mode: full-resolution images"
            )

        else:

            print(
                f"Patch size: "
                f"{self.patch_size}x{self.patch_size}"
            )

        # --------------------------------------------------
        # Optional: show first few pairs
        # --------------------------------------------------

        print("Example pairs:")

        for noisy_path, ground_truth_path in self.pairs[:3]:

            print(
                f"  {noisy_path}"
            )

            print(
                f"    -> {ground_truth_path}"
            )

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
        noisy,
        ground_truth,
    ):

        # --------------------------------------------------
        # Verify dimensions
        # --------------------------------------------------

        if noisy.size != ground_truth.size:

            raise ValueError(
                "Noisy and ground-truth images have "
                "different dimensions:\n"
                f"Noisy:        {noisy.size}\n"
                f"Ground truth: {ground_truth.size}"
            )

        # --------------------------------------------------
        # Full-resolution mode
        # --------------------------------------------------

        if self.full_resolution:

            return noisy, ground_truth

        # --------------------------------------------------
        # No patch size
        # --------------------------------------------------

        if self.patch_size is None:

            return noisy, ground_truth

        width, height = noisy.size

        # --------------------------------------------------
        # Image smaller than patch
        # --------------------------------------------------

        if (
            width < self.patch_size
            or height < self.patch_size
        ):

            noisy = noisy.resize(
                (
                    self.patch_size,
                    self.patch_size,
                ),
                Image.Resampling.BICUBIC,
            )

            ground_truth = ground_truth.resize(
                (
                    self.patch_size,
                    self.patch_size,
                ),
                Image.Resampling.BICUBIC,
            )

            return noisy, ground_truth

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

            x = (
                width - self.patch_size
            ) // 2

            y = (
                height - self.patch_size
            ) // 2

        # --------------------------------------------------
        # Crop both images identically
        # --------------------------------------------------

        box = (
            x,
            y,
            x + self.patch_size,
            y + self.patch_size,
        )

        noisy = noisy.crop(box)

        ground_truth = ground_truth.crop(box)

        return noisy, ground_truth
        
    
    # ======================================================
    # Paired augmentation
    # ======================================================

    def augment_pair(
        self,
        noisy,
        ground_truth,
    ):

        # --------------------------------------------------
        # Horizontal flip
        # --------------------------------------------------

        if random.random() > 0.5:

            noisy = noisy.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

            ground_truth = ground_truth.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        # --------------------------------------------------
        # Vertical flip
        # --------------------------------------------------

        if random.random() > 0.5:

            noisy = noisy.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

            ground_truth = ground_truth.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

        return noisy, ground_truth
    
    def add_noise(
        self,
        noisy,
        ground_truth,
    ):
        if self.noise:
            noise_strength = self.noise_strength

            # Randomly choose noise type
            noise_type = torch.randint(0, 2, (1,)).item()

            if noise_type == 0:
                # Speckle
                noise = torch.randn_like(noisy) * (0.50 * noise_strength)
                noisy = noisy + noisy * noise

            else:
                # Salt and pepper
                mask = torch.rand(
                    noisy.shape[1:],
                    device=noisy.device
                )

                salt_mask = mask < (noise_strength / 2)
                pepper_mask = (
                    (mask >= noise_strength / 2) &
                    (mask < noise_strength)
                )

                salt_mask = salt_mask.unsqueeze(0)
                pepper_mask = pepper_mask.unsqueeze(0)

                noisy = torch.where(
                    salt_mask,
                    torch.ones_like(noisy),
                    noisy
                )

                noisy = torch.where(
                    pepper_mask,
                    torch.zeros_like(noisy),
                    noisy
                )

            noisy = torch.clamp(noisy, 0, 1)

        return noisy, ground_truth
    
    def save_examples(self, output_dir="training_examples", num_images=3):
        os.makedirs(output_dir, exist_ok=True)

        for i in range(min(num_images, len(self))):
            noisy, ground_truth = self[i]

            transforms.ToPILImage()(noisy).save(
                os.path.join(output_dir, f"{i:02d}_input.png")
            )

            transforms.ToPILImage()(ground_truth).save(
                os.path.join(output_dir, f"{i:02d}_ground_truth.png")
            )

        print(f"Saved {min(num_images, len(self))} training examples to:")
        print(f"  {output_dir}")
    
    # ======================================================
    # Get item
    # ======================================================

    def __getitem__(self, idx):

        noisy_path, ground_truth_path = self.pairs[idx]

        # --------------------------------------------------
        # Load images
        # --------------------------------------------------

        noisy = Image.open(
            noisy_path
        ).convert("RGB")

        ground_truth = Image.open(
            ground_truth_path
        ).convert("RGB")

        # --------------------------------------------------
        # Crop
        # --------------------------------------------------

        noisy, ground_truth = self.crop_pair(
            noisy,
            ground_truth,
        )

        # --------------------------------------------------
        # Augmentation
        # --------------------------------------------------

        if self.augment:

            noisy, ground_truth = self.augment_pair(
                noisy,
                ground_truth,
            )

        # --------------------------------------------------
        # Convert to tensors
        # --------------------------------------------------

        noisy = self.to_tensor(noisy)

        ground_truth = self.to_tensor(ground_truth)
        
        #add noise
        if self.noise:
            noisy, ground_truth = self.add_noise(
                noisy,
                ground_truth,
            )

        # --------------------------------------------------
        # Return:
        #
        # noisy       = model input
        # ground_truth = target
        # --------------------------------------------------

        return noisy, ground_truth