from collections import deque
import os
import random
import sys
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle
import hashlib
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import tarfile
import tempfile
from itertools import product
import numpy as np
from tqdm import tqdm
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from dataclasses import dataclass, asdict
from typing import Optional, List
from models.denoising.vtrm_denoise import ImageVisionTRMDenoiser as ImageVisionTRM
from training.denoising.img_processor import (
    ArchiveReader,
    ImageLoader,
    load_splits,
    add_noise,
    SPLITS_DIR,
    DATASET_PATH,
    _list_archives,
)
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # headless backend, safe inside training loops
import matplotlib.pyplot as plt
from torchmetrics.image import StructuralSimilarityIndexMeasure
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
    force=True,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATASET_PATH = os.path.join(os.path.dirname(__file__), "../../training/denoising")
SPLITS_DIR = os.path.join(os.path.dirname(__file__), "../../training/splits")
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "../../training/samples")

def _list_archives():
    """Return full paths to supported dataset archives."""
    if not os.path.isdir(DATASET_PATH):
        return []
    return [
        os.path.join(DATASET_PATH, f)
        for f in os.listdir(DATASET_PATH)
        if f.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz"))
    ]

DATASETS = _list_archives()

TRAIN_PERCENTAGE = 50
VAL_PERCENTAGE = 25
TEST_PERCENTAGE = 100 - TRAIN_PERCENTAGE - VAL_PERCENTAGE

DATASET_SEED = 42

NOISE_TYPES = ["gaussian", "poisson", "speckle", "salt_pepper"]
NOISE_LEVELS = [0.10, 0.25, 0.50, 0.75, 0.80]

BATCH_SIZE = 1
NUM_WORKERS = 4

VTRM_KERNEL_SIZE = 512

VALID_SIZES = {32, 64, 128, 256, 512}
SAMPLE_NOISE_THRESHOLD = 0.50
MAX_SAMPLES_PER_EPOCH = 40 

def calculate_image_metrics(prediction, target):
    # Raw MSE
    mse = torch.mean((prediction - target) ** 2)

    # PSNR
    if mse.item() == 0:
        psnr = float("inf")
    else:
        psnr = 10.0 * torch.log10(1.0 / mse).item()

    # SSIM
    ssim = ssim_metric(prediction, target).item()

    return mse.item(), psnr, ssim

def _to_display(img_tensor):
    """(C, H, W) tensor -> (H, W[, C]) numpy array."""
    img = img_tensor.detach().cpu().float()
    img = img.permute(1, 2, 0).numpy()

    if img.shape[-1] == 1:
        img = img[..., 0]

    return img


def _to_residual_display(img_tensor):
    """
    Visualize a residual/noise tensor symmetrically around zero.

    Zero -> middle gray
    Negative -> darker
    Positive -> brighter
    """
    img = img_tensor.detach().cpu().float()

    img = img[:3]
    img = img.permute(1, 2, 0).numpy()

    max_abs = max(
        abs(img.min()),
        abs(img.max())
    )

    if max_abs < 1e-8:
        return img + 0.5

    img = img / (2 * max_abs) + 0.5

    return img.clip(0.0, 1.0)

def save_denoising_visualization(
    noisy,
    noise,
    initial_clean,
    correction,
    clean,
    ground_truth,
    noise_level,
    save_path,
    loss,
    mse_loss,
    ssim_loss
):
    """
    Visualize the complete denoising/refinement pipeline.

    Order:
        Input
        Noise
        Initial Clean
        Correction
        Clean
        Ground Truth
    """

    noisy = noisy[:3]
    noise = noise[:3]
    initial_clean = initial_clean[:3]
    correction = correction[:3]
    clean = clean[:3]
    ground_truth = ground_truth[:3]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8)
    )

    images = [
        ("Input (noisy)", noisy, False),
        ("Predicted noise", noise, True),
        ("Initial clean", initial_clean, False),
        ("Refinement correction", correction, True),
        ("Final clean", clean, False),
        ("Ground truth", ground_truth, False),
    ]

    for ax, (title, tensor, residual) in zip(
        axes.flat,
        images
    ):

        if residual:
            display = _to_residual_display(tensor)

            ax.imshow(
                display,
                cmap="seismic" if display.ndim == 2 else None,
                vmin=0,
                vmax=1
            )

        else:
            display = _to_display(tensor)

            ax.imshow(
                display,
                cmap="gray" if display.ndim == 2 else None,
                vmin=0,
                vmax=1
            )

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"Noise level: {noise_level:.2f} | Loss: {loss:.2f} (MSE: {mse_loss:.2f} | SSIM: {ssim_loss:.2f})",
        fontsize=14
    )

    fig.tight_layout()

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )

    fig.savefig(
        save_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

def generate_denoising_channels(
    image,
    gaussian_kernel_size=5,
    gaussian_sigma=1.0,
    bilateral_kernel_size=5,
    bilateral_sigma_color=0.1,
    bilateral_sigma_space=2.0,
    local_variance_kernel_size=7):
    """
    Generate the 11-channel representation used by the denoiser.

    Supported image sizes:
        32x32
        64x64
        128x128
        256x256
        512x512

    Input:
        NumPy:
            (H, W, 3)
            (3, H, W)

        Torch:
            (H, W, 3)
            (3, H, W)

        Values:
            [0, 1] or [0, 255]

    Output:
        torch.Tensor

        Shape:
            (11, H, W)

        Channels:
            0  R
            1  G
            2  B
            3  Gaussian residual
            4  Bilateral residual
            5  Gradient magnitude
            6  Local variance
            7  Laplacian
            8  Haar R
            9  Haar G
            10 Haar B
    """
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image)

    image = image.float()

    if image.ndim != 3:
        raise ValueError(
            f"Expected image with 3 dimensions, got "
            f"{image.ndim} dimensions."
        )

    # HWC -> CHW
    if image.shape[-1] == 3:
        image = image.permute(2, 0, 1)

    elif image.shape[0] == 3:
        pass

    else:
        raise ValueError(
            f"Expected RGB image, got shape {tuple(image.shape)}"
        )

    # ============================================================
    # Validate spatial dimensions
    # ============================================================

    _, H, W = image.shape

    if H != W:
        raise ValueError(
            f"Expected square image, got {H}x{W}"
        )

    if H not in VALID_SIZES:
        raise ValueError(
            f"Unsupported image size {H}x{W}. "
            f"Supported sizes are: "
            f"{sorted(VALID_SIZES)}"
        )

    # ============================================================
    # Convert [0,255] -> [0,1]
    # ============================================================

    if image.max() > 1.0:
        image = image / 255.0

    image = image.clamp(0.0, 1.0)

    x = image.unsqueeze(0)

    # ============================================================
    # Original RGB
    # ============================================================

    rgb = x

    # ============================================================
    # Gaussian residual
    # ============================================================

    gaussian = gaussian_blur(
        x,
        kernel_size=gaussian_kernel_size,
        sigma=gaussian_sigma
    )

    gaussian_residual = (
        x - gaussian
    ).mean(
        dim=1,
        keepdim=True
    )

    # ============================================================
    # Bilateral residual
    # ============================================================

    bilateral = bilateral_filter(
        x,
        kernel_size=bilateral_kernel_size,
        sigma_color=bilateral_sigma_color,
        sigma_space=bilateral_sigma_space
    )

    bilateral_residual = (
        x - bilateral
    ).mean(
        dim=1,
        keepdim=True
    )

    # ============================================================
    # Gradient magnitude
    # ============================================================

    gradient_magnitude = compute_gradient_magnitude(x)

    # ============================================================
    # Local variance
    # ============================================================

    local_variance = compute_local_variance(
        x,
        kernel_size=local_variance_kernel_size
    )

    # ============================================================
    # Laplacian
    # ============================================================

    laplacian = compute_laplacian(x)

    # ============================================================
    # Haar representation
    # ============================================================

    haar_channels = []

    for channel in range(3):

        haar = haar_concat(
            x[:, channel:channel + 1]
        )

        haar_channels.append(haar)

    haar = torch.cat(
        haar_channels,
        dim=1
    )

    # ============================================================
    # Scale derived features
    # ============================================================

    # Residuals and Laplacian are signed.
    #
    # Instead of min-max normalization, use fixed scaling.
    # This preserves the magnitude of the residual/noise.

    gaussian_residual = gaussian_residual.clamp(-1, 1)

    bilateral_residual = bilateral_residual.clamp(-1, 1)

    laplacian = laplacian.clamp(-1, 1)

    # Gradient and variance are naturally non-negative.
    gradient_magnitude = gradient_magnitude.clamp(0, 1)

    local_variance = local_variance.clamp(0, 1)

    # Haar coefficients are signed.
    haar = haar.clamp(-1, 1)

    # ============================================================
    # Concatenate
    # ============================================================

    features = torch.cat(
        [
            rgb,
            gaussian_residual,
            bilateral_residual,
            gradient_magnitude,
            local_variance,
            laplacian,
            haar,
        ],
        dim=1
    )

    return features.squeeze(0)


# ================================================================
# Gaussian blur
# ================================================================

def gaussian_blur(
    x,
    kernel_size=5,
    sigma=1.0
):

    if kernel_size % 2 == 0:
        raise ValueError(
            "Gaussian kernel size must be odd."
        )

    radius = kernel_size // 2

    coords = torch.arange(
        -radius,
        radius + 1,
        device=x.device,
        dtype=x.dtype
    )

    kernel_1d = torch.exp(
        -(coords ** 2) /
        (2 * sigma ** 2)
    )

    kernel_1d /= kernel_1d.sum()

    kernel_2d = (
        kernel_1d[:, None] *
        kernel_1d[None, :]
    )

    C = x.shape[1]

    kernel = kernel_2d.view(
        1, 1,
        kernel_size,
        kernel_size
    ).repeat(
        C, 1, 1, 1
    )

    radius = kernel_size // 2

    x = F.pad(
        x,
        (radius, radius, radius, radius),
        mode="reflect"
    )

    return F.conv2d(
        x,
        kernel,
        groups=C
    )


# ================================================================
# Bilateral filter
# ================================================================

def bilateral_filter(
    x,
    kernel_size=5,
    sigma_color=0.1,
    sigma_space=2.0
):

    B, C, H, W = x.shape

    radius = kernel_size // 2

    coords = torch.arange(
        -radius,
        radius + 1,
        device=x.device,
        dtype=x.dtype
    )

    yy, xx = torch.meshgrid(
        coords,
        coords,
        indexing="ij"
    )

    spatial = torch.exp(
        -(xx ** 2 + yy ** 2) /
        (2 * sigma_space ** 2)
    )

    spatial = spatial.reshape(
        1,
        1,
        kernel_size * kernel_size,
        1,
        1
    )

    padded = F.pad(
        x,
        (
            radius,
            radius,
            radius,
            radius
        ),
        mode="reflect"
    )

    patches = F.unfold(
        padded,
        kernel_size=kernel_size
    )

    patches = patches.view(
        B,
        C,
        kernel_size * kernel_size,
        H,
        W
    )

    center = x.unsqueeze(2)

    diff = patches - center

    range_weight = torch.exp(
        -(diff ** 2) /
        (2 * sigma_color ** 2)
    )

    weights = (
        spatial *
        range_weight
    )

    weights_sum = weights.sum(
        dim=2,
        keepdim=True
    )

    result = (
        patches * weights
    ).sum(
        dim=2,
        keepdim=True
    ) / (
        weights_sum + 1e-8
    )

    return result.squeeze(2)


# ================================================================
# Gradient magnitude
# ================================================================

def compute_gradient_magnitude(x):

    sobel_x = torch.tensor(
        [
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ],
        dtype=x.dtype,
        device=x.device
    )

    sobel_y = torch.tensor(
        [
            [-1, -2, -1],
            [ 0,  0,  0],
            [ 1,  2,  1]
        ],
        dtype=x.dtype,
        device=x.device
    )

    sobel_x = sobel_x.view(
        1, 1, 3, 3
    ).repeat(
        3, 1, 1, 1
    )

    sobel_y = sobel_y.view(
        1, 1, 3, 3
    ).repeat(
        3, 1, 1, 1
    )

    gx = F.conv2d(
        x,
        sobel_x,
        padding=1,
        groups=3
    )

    gy = F.conv2d(
        x,
        sobel_y,
        padding=1,
        groups=3
    )

    magnitude = torch.sqrt(
        gx ** 2 +
        gy ** 2 +
        1e-8
    )

    return magnitude.mean(
        dim=1,
        keepdim=True
    )


# ================================================================
# Local variance
# ================================================================

def compute_local_variance(
    x,
    kernel_size=7
):

    padding = kernel_size // 2

    mean = F.avg_pool2d(
        x,
        kernel_size,
        stride=1,
        padding=padding
    )

    mean_sq = F.avg_pool2d(
        x ** 2,
        kernel_size,
        stride=1,
        padding=padding
    )

    variance = (
        mean_sq -
        mean ** 2
    )

    variance = variance.clamp(
        min=0
    )

    return variance.mean(
        dim=1,
        keepdim=True
    )


# ================================================================
# Laplacian
# ================================================================

def compute_laplacian(x):

    kernel = torch.tensor(
        [
            [0,  1, 0],
            [1, -4, 1],
            [0,  1, 0]
        ],
        dtype=x.dtype,
        device=x.device
    )

    kernel = kernel.view(
        1, 1, 3, 3
    ).repeat(
        3, 1, 1, 1
    )

    laplacian = F.conv2d(
        x,
        kernel,
        padding=1,
        groups=3
    )

    return laplacian.mean(
        dim=1,
        keepdim=True
    )


# ================================================================
# Haar transform
# ================================================================

def haar_concat(x):

    """
    Single-level Haar DWT followed by spatial concatenation.

    Input:
        (B, 1, H, W)

    Output:
        (B, 1, H, W)

    Layout:

        ┌──────────┬──────────┐
        │    LL    │    LH    │
        ├──────────┼──────────┤
        │    HL    │    HH    │
        └──────────┴──────────┘
    """

    s = 1.0 / np.sqrt(2.0)

    LL = torch.tensor(
        [
            [s, s],
            [s, s]
        ],
        dtype=x.dtype,
        device=x.device
    )

    LH = torch.tensor(
        [
            [-s, -s],
            [ s,  s]
        ],
        dtype=x.dtype,
        device=x.device
    )

    HL = torch.tensor(
        [
            [-s,  s],
            [-s,  s]
        ],
        dtype=x.dtype,
        device=x.device
    )

    HH = torch.tensor(
        [
            [ s, -s],
            [-s,  s]
        ],
        dtype=x.dtype,
        device=x.device
    )

    filters = torch.stack(
        [LL, LH, HL, HH]
    ).unsqueeze(1)

    coeffs = F.conv2d(
        x,
        filters,
        stride=2
    )

    LL = coeffs[:, 0:1]
    LH = coeffs[:, 1:2]
    HL = coeffs[:, 2:3]
    HH = coeffs[:, 3:4]

    top = torch.cat(
        [LL, LH],
        dim=3
    )

    bottom = torch.cat(
        [HL, HH],
        dim=3
    )

    return torch.cat(
        [top, bottom],
        dim=2
    )

def _index_single_archive(dataset_path, samples_subset, kernel_size):
    """
    Open ONE archive, read dimensions for all its samples, close it.
    Returns a list of patch_map entries.
    """
    reader = ArchiveReader(dataset_path)
    patch_entries = []
    try:
        reader.open()
        for s_idx, sample in samples_subset:
            try:
                if sample.image_type == "raw":
                    # .mat files must be loaded to get shape
                    arr = ImageLoader.load(reader, sample.clean_ref, "raw")
                    h, w = arr.shape[:2]
                else:
                    # Read compressed bytes once; PIL parses the header
                    # without decoding full pixels if we only touch .size
                    data = reader.read(sample.clean_ref)
                    with Image.open(BytesIO(data)) as img:
                        w, h = img.size
            except Exception as e:
                logger.warning(f"Skipping {sample.clean_ref}: {e}")
                continue

            pad_h = (kernel_size - h % kernel_size) % kernel_size
            pad_w = (kernel_size - w % kernel_size) % kernel_size
            n_rows = (h + pad_h) // kernel_size
            n_cols = (w + pad_w) // kernel_size

            for r, c in product(range(n_rows), range(n_cols)):
                patch_entries.append((s_idx, r, c, h, w, pad_h, pad_w))
    finally:
        reader.close()
    return patch_entries


class PatchDenoisingDataset(Dataset):
    def __init__(
        self,
        splits_path,
        split="train",
        kernel_size=512,
        seed=42,
        cache_dir=None,
        max_index_workers=4,
    ):
        self.kernel_size = kernel_size
        self.seed = seed
        self.split = split

        train_refs, val_refs, test_refs = load_splits(splits_path)
        self.samples = {"train": train_refs, "val": val_refs, "test": test_refs}[split]

        # ------------------------------------------------------------------
        # 1. Try loading a cached patch map
        # ------------------------------------------------------------------
        if cache_dir is None:
            cache_dir = SPLITS_DIR
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Hash the splits file so the cache invalidates if splits change
        splits_hash = hashlib.md5(open(splits_path, "rb").read()).hexdigest()[:8]
        cache_file = cache_dir / (
            f"{Path(splits_path).stem}_{split}_k{kernel_size}_{splits_hash}.pkl"
        )

        if cache_file.exists():
            logger.info(f"Loading cached patch map from {cache_file}")
            with open(cache_file, "rb") as f:
                self.patch_map = pickle.load(f)
            logger.info(f"Total patches in '{split}': {len(self.patch_map):,}")
            return

        # ------------------------------------------------------------------
        # 2. Fast indexing: group by archive, open once per archive
        # ------------------------------------------------------------------
        logger.info(f"Indexing patches for '{split}' ...")

        by_archive = defaultdict(list)
        for s_idx, sample in enumerate(self.samples):
            by_archive[sample.dataset_path].append((s_idx, sample))

        self.patch_map = []
        archive_items = list(by_archive.items())

        # If you have multiple archives, index them in parallel
        if len(archive_items) > 1:
            with ThreadPoolExecutor(max_workers=min(len(archive_items), max_index_workers)) as ex:
                futures = {
                    ex.submit(_index_single_archive, dp, grp, kernel_size): Path(dp).name
                    for dp, grp in archive_items
                }
                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="Indexing archives",
                ):
                    self.patch_map.extend(future.result())
        else:
            # Single archive: sequential is fine, no thread overhead needed
            for dp, grp in tqdm(archive_items, desc="Indexing archive"):
                self.patch_map.extend(_index_single_archive(dp, grp, kernel_size))

        # ------------------------------------------------------------------
        # 3. Save cache
        # ------------------------------------------------------------------
        with open(cache_file, "wb") as f:
            pickle.dump(self.patch_map, f)
        logger.info(f"Cached patch map -> {cache_file}")
        logger.info(f"Total patches in '{split}': {len(self.patch_map):,}")

    def __len__(self):
        return len(self.patch_map)

    def __getitem__(self, idx):
        s_idx, row, col, h, w, pad_h, pad_w = self.patch_map[idx]
        sample = self.samples[s_idx]
        noise_level = sample.noise_level if sample.noise_level is not None else -1.0

        # Open/close archive per sample so multiprocessing works safely
        archive = ArchiveReader(sample.dataset_path)
        try:
            clean = ImageLoader.load(archive, sample.clean_ref, sample.image_type)

            if sample.noisy_ref is not None and sample.is_real_noisy:
                noisy = ImageLoader.load(archive, sample.noisy_ref, sample.image_type)
            else:
                noise_seed = self.seed * 1_000_003 + idx
                noise_level = sample.noise_level if sample.noise_level is not None else 0.10
                noisy = add_noise(
                    clean,
                    percentage=noise_level,
                    noise_type=sample.noise_type,
                    seed=noise_seed,
                )
        finally:
            archive.close()

        # Pad to multiple of kernel_size
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        if clean.ndim == 2:  # Grayscale (H, W)
            clean = np.pad(
                clean,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=-1,
            )
            noisy = np.pad(
                noisy,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=-1,
            )
            clean = clean[..., np.newaxis]  # (H, W, 1)
            noisy = noisy[..., np.newaxis]
        else:  # RGB (H, W, C)
            clean = np.pad(
                clean,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=-1,
            )
            noisy = np.pad(
                noisy,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=-1,
            )

        # Extract patch
        k = self.kernel_size
        i = row * k
        j = col * k
        clean_patch = clean[i : i + k, j : j + k]
        noisy_patch = noisy[i : i + k, j : j + k]

        # To tensor (C, H, W)
        clean_patch = torch.from_numpy(clean_patch).float()
        noisy_patch = torch.from_numpy(noisy_patch).float()
        if clean_patch.ndim == 3:
            clean_patch = clean_patch.permute(2, 0, 1)
            noisy_patch = noisy_patch.permute(2, 0, 1)
        else:
            clean_patch = clean_patch.unsqueeze(0)
            noisy_patch = noisy_patch.unsqueeze(0)

        
        return noisy_patch, clean_patch, noise_level


# -----------------------------------------------------------------------------
# Training Loop
# -----------------------------------------------------------------------------
def run():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    logger.info(f"Datasets found: {DATASETS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # NOTE: Your model is instantiated with in_ch=5, but your images are
    # RGB (3 channels). You must either:
    #   1. Change your model to in_ch=3, or
    #   2. Stack extra channels (e.g. noise-level maps) before the forward pass.
    # Below assumes you change the model to in_ch=3.
    # ------------------------------------------------------------------
    model = ImageVisionTRM(
        in_ch=3,
        target_ch=3,
        extrapolated_ch=4,
        kernel_size=VTRM_KERNEL_SIZE,
        K=3,
    ).to(device)

    ssim_metric = StructuralSimilarityIndexMeasure(
        data_range=1.0
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    logger.info(f"Parameters : {num_params:,} ({num_params / 1e6:.2f}M)")
    logger.info(f"Size       : {param_bytes / 1024**2:.2f} MB")
    logger.info(f"Device     : {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion1 = torch.nn.MSELoss()
    criterion2 = torch.nn.L1Loss()
    # ------------------------------------------------------------------
    # Train on each dataset sequentially
    # ------------------------------------------------------------------
    for dataset_path in DATASETS[::-1]:
        dataset_name = Path(dataset_path).stem
        splits_path = os.path.join(SPLITS_DIR, f"{dataset_name}_splits.json")

        if not Path(splits_path).exists():
            logger.warning(
                f"Splits not found for {dataset_name}. "
                f"Run your dataset generation script first to create {splits_path}"
            )
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"{'='*60}")

        train_ds = PatchDenoisingDataset(
            splits_path, split="train", kernel_size=VTRM_KERNEL_SIZE, seed=DATASET_SEED
        )
        val_ds = PatchDenoisingDataset(
            splits_path, split="val", kernel_size=VTRM_KERNEL_SIZE, seed=DATASET_SEED
        )
        test_ds = PatchDenoisingDataset(
            splits_path, split="test", kernel_size=VTRM_KERNEL_SIZE, seed=DATASET_SEED
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=True,   # keep workers alive between epochs
            prefetch_factor=8,         # each worker preloads 4 batches ahead
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4,
        )

        logger.info(f"Train patches: {len(train_ds):,} | Val patches: {len(val_ds):,}")

        best_val_loss = float("inf")
        num_epochs = 20  # Adjust to your needs
        seq = train_ds.__len__() //num_epochs
        for epoch in range(num_epochs):
            # ---- Train ----
            total_squared_error = 0.0
            total_pixels = 0
            ssim_values_train = []
            model.train()
            train_loss = 0.0
            samples_saved_this_epoch = 0
            pbar = tqdm(
                train_loader,
                desc=f"{dataset_name} Epoch {epoch+1}/{num_epochs} [Train]",
            )
            for noisy, clean, noise_level in pbar:
                #noisy = generate_denoising_channels(noisy.squeeze(0))
                #noisy = noisy.unsqueeze(0)
                processed=None
                noisy = noisy.to(device, non_blocking=True)
                clean = clean.to(device, non_blocking=True)

                optimizer.zero_grad()
                output, initial_clean, noise, correction = model(noisy)
                ssim = ssim_metric(output, clean).item()
                mse = criterion1(output, clean)
                loss =  0.8 * (1- ssim) + mse * 0.2
                #scaled_loss = loss * VTRM_KERNEL_SIZE * VTRM_KERNEL_SIZE  # + criterion2(output, clean) * 0)Scale loss by number of pixels
                squared_error = (output - clean) ** 2

                total_squared_error += squared_error.sum().item()
                total_pixels += squared_error.numel()
                ssim = ssim_metric(output, clean).item()
                ssim_values_train.append(ssim)

                if ssim < 0.90:
                    processed=True
                    processed_image = output
                    ultra_filtered_image, second_clean, second_noise, second_correction = model(processed_image)
                    ssim_ultra=ssim_metric(ultra_filtered_image, clean).item()
                    mse_ultra=criterion1(ultra_filtered_image,clean)
                    ultra_loss= 0.8 * ssim_ultra + 0.2 * mse_ultra

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.2f}", ssim=f"{ssim:.2f}")

                if  pbar.n % 5000==0:
                    for i in range(noisy.shape[0]):
                        nl = noise_level[i].item()
                    save_path = os.path.join(
                        SAMPLES_DIR, dataset_name + "+SSIM_2P",
                        f"epoch{epoch+1}_train_step{pbar.n}_sample{i}_nl{nl:.2f}.png",
                    )
                    save_denoising_visualization(
                        noisy=noisy[0],
                        noise=noise[0],
                        initial_clean=initial_clean[0],
                        correction=correction[0],
                        clean=output[0],
                        ground_truth=clean[0],
                        noise_level=nl,
                        save_path=save_path,
                        loss=loss.item(),
                        mse_loss=mse,
                        ssim_loss=ssim
                    )
                    if processed:
                        save_path = os.path.join(
                            SAMPLES_DIR, dataset_name + "+SSIM_2P",
                            f"epoch{epoch+1}_train_step{pbar.n}_sample{i}_nl{nl:.2f}_ultra.png",
                        )
                        save_denoising_visualization(
                            noisy=processed_image[0],
                            noise=second_noise[0],
                            initial_clean=second_clean[0],
                            correction=second_correction[0],
                            clean=ultra_filtered_image[0],
                            ground_truth=clean[0],
                            noise_level=nl,
                            save_path=save_path,
                            loss=ultra_loss.item(),
                            mse_loss=mse_ultra,
                            ssim_loss=ssim_ultra
                        )
                           
                        #if pbar.n > seq * (epoch+1):
                    mean_mse = total_squared_error / total_pixels

                    mean_psnr = 10.0 * np.log10(1.0 / mean_mse)

                    mean_ssim = np.mean(ssim_values_train)

                    print(f"MSE:  {mean_mse:.8f}")
                    print(f"PSNR: {mean_psnr:.3f} dB")
                    print(f"SSIM: {mean_ssim:.5f}")

                    ckpt = {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": mean_mse,
                    }
                    save_path = f"best_{dataset_name}_1loss_simm.pth"
                    torch.save(ckpt, save_path)
                    logger.info(f"Saved new best model -> {save_path}")
                 #   break
            avg_train = train_loss / len(train_loader)

            # ---- Validate ----
            model.eval()
            val_loss = 0.0
            total_squared_error = 0.0
            total_pixels = 0
            ssim_values_val = []
            count = 0
            sv = epoch * val_ds.__len__() // num_epochs
            pbarv = tqdm(
                val_loader,
                desc=f"{dataset_name} Epoch {epoch+1}/{num_epochs} [VAL]",
                leave=False,
            )
            with torch.no_grad():
                for noisy, clean, noise_level in pbarv:
                    # noisy = generate_denoising_channels(noisy.squeeze(0))
                    # noisy = noisy.unsqueeze(0)
                    processed=None
                    noisy = noisy.to(device, non_blocking=True)
                    clean = clean.to(device, non_blocking=True)
                    output, initial_clean, noise, corection = model(noisy)
                    ssim = ssim_metric(output, clean).item()
                    mse = criterion1(output, clean)
                    val_loss +=  (1-ssim)*0.8 + mse * 0.2
                    scaled_loss = val_loss * VTRM_KERNEL_SIZE * VTRM_KERNEL_SIZE  # + criterion2(output, clean) * 0)Scale loss by number of pixels
                    squared_error = (output - clean) ** 2

                    total_squared_error += squared_error.sum().item()
                    total_pixels += squared_error.numel()
                   
                    ssim_values_val.append(ssim)

                    if ssim < 0.90:
                        processed=True
                        processed_image = output
                        ultra_filtered_image, second_clean, second_noise, second_correction = model(processed_image)
                        ssim_ultra=ssim_metric(ultra_filtered_image, clean).item()
                        mse_ultra=criterion1(ultra_filtered_image,clean)
                        ultra_loss= 0.8 * ssim_ultra + 0.2 * mse_ultra

                    if  pbarv.n % 5000==0:
                        for i in range(noisy.shape[0]):
                            nl = noise_level[i].item()
                        save_path = os.path.join(
                            SAMPLES_DIR, dataset_name + "+SSIM_2P",
                            f"epoch{epoch+1}_val_step{pbarv.n}_sample{i}_nl{nl:.2f}.png",
                        )
                        save_denoising_visualization(
                            noisy=noisy[0],
                            noise=noise[0],
                            initial_clean=initial_clean[0],
                            correction=correction[0],
                            clean=output[0],
                            ground_truth=clean[0],
                            noise_level=nl,
                            save_path=save_path,
                            loss=val_loss.item(),
                            mse_loss=mse,
                            ssim_loss=ssim
                        )
                        if processed:
                            save_path = os.path.join(
                                SAMPLES_DIR, dataset_name + "+SSIM_2P",
                                f"epoch{epoch+1}_val_step{pbar.n}_sample{i}_nl{nl:.2f}_ultra.png",
                            )
                            save_denoising_visualization(
                                noisy=processed_image[0],
                                noise=second_noise[0],
                                initial_clean=second_clean[0],
                                correction=second_correction[0],
                                clean=ultra_filtered_image[0],
                                ground_truth=clean[0],
                                noise_level=nl,
                                save_path=save_path,
                                loss=ultra_loss.item(),
                                mse_loss=mse_ultra,
                                ssim_loss=ssim_ultra
                            )

                    #if pbarv.n > val_ds.__len__() // num_epochs * (epoch+1):
            mean_mse = total_squared_error / total_pixels

            mean_psnr = 10.0 * np.log10(1.0 / mean_mse)

            mean_ssim = np.mean(ssim_values_train)

            print(f"MSE:  {mean_mse:.8f}")
            print(f"PSNR: {mean_psnr:.3f} dB")
            print(f"SSIM: {mean_ssim:.5f}")
                       # break
            avg_val = val_loss / len(val_loader)
            logger.info(f"Epoch {epoch+1}: Train={avg_train:.6f} | Val={avg_val:.6f}")

            if avg_val < best_val_loss:
                best_val_loss = avg_val
                ckpt = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": avg_val,
                }
                save_path = f"best_{dataset_name}_1loss.pth"
                torch.save(ckpt, save_path)
                logger.info(f"Saved new best model -> {save_path}")

        logger.info(f"Finished training on {dataset_name}\n")

        pbar = tqdm(
            test_loader,
            desc=f"{dataset_name} [Test]",
        )
        test_loss = 0.0
        model.eval()
        with torch.no_grad():
            for noisy, clean, noise_level in tqdm(
                test_loader,
                desc=f"{dataset_name} [Test]",
                leave=False,
            ):
                # noisy = generate_denoising_channels(noisy.squeeze(0))
                # noisy = noisy.unsqueeze(0)
                noisy = noisy.to(device, non_blocking=True)
                clean = clean.to(device, non_blocking=True)
                output, initial_clean, noise, corection = model(noisy)
                test_loss += (criterion1(output, clean) * 1  + criterion2(output, clean) * 0) * VTRM_KERNEL_SIZE * VTRM_KERNEL_SIZE  # Scale loss by number of pixels

        avg_test = test_loss / len(test_loader)
        logger.info(f"Test loss on {dataset_name}: {avg_test:.6f}")

    logger.info("All done.")


if __name__ == "__main__":
    run()