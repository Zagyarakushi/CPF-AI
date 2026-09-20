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
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # headless backend, safe inside training loops
import matplotlib.pyplot as plt
from torchmetrics.image import StructuralSimilarityIndexMeasure
from models.denoising.vtrm_denoise import ImageVisionTRMDenoiser as ImageVisionTRM
from kornia.filters import sobel
from kornia.color import rgb_to_lab
import lpips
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

DATASET_SEED = 42
BATCH_SIZE = 1
NUM_WORKERS = 4
VTRM_KERNEL_SIZE = 512 #32 #256, 512, 600, 768
VALID_SIZES = {32, 64, 128, 256, 512}

# -----------------------------------------------------------------------------
# Training / patch configuration
# -----------------------------------------------------------------------------
NUM_EPOCHS=100
PATCH_SIZE = VTRM_KERNEL_SIZE
PADDING_MODE = "reflect"
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4

#Low-light restoration loss weights
SSIM_WEIGHT = 0.50
CHARB_WEIGHT = 0.25
EDGE_WEIGHT = 0
LPIPS_WEIGHT = 0.25

#loss for light saturation and color correction
MAE_WEIGHT = 0
MSE_WEIGHT = 0
HIST_WEIGHT = 0.25
COLOUR_WEIGHT = 0.50
CHROMA_WEIGHT = 0.25

CHECKPOINT_DIR = Path("checkpoints")
BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model_{VTRM_KERNEL_SIZE}.pt"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_model_{VTRM_KERNEL_SIZE}.pt"
VISUALIZE_EVERY_IMAGES = 500
PATCH_BATCH_SIZE = 1
GRADIENT_CLIP_NORM = None
VISUALIZATION_DIR = Path(f"training_visualizations_SSIM_CHARB_HIST_COLOR_LPIPS_MAE_{VTRM_KERNEL_SIZE}")
MAX_VISUALIZATIONS_PER_CHECKPOINT = None
CLAMP_OUTPUT = True

TRAIN_INPUT_DIR = Path("LOLv2_processed/train/Low")
TRAIN_GT_DIR = Path("LOLv2_processed/train/GT")

VAL_INPUT_DIR = Path("LOLv2_processed/val/Low")
VAL_GT_DIR = Path("LOLv2_processed/val/GT")

TEST_INPUT_DIR = Path("LOLv2_processed/test/Low")
TEST_GT_DIR = Path("LOLv2_processed/test/GT")

def crop_padding(
    image: torch.Tensor,
    padding: tuple[int, int, int, int],
) -> torch.Tensor:
    """
    Remove padding from a [C,H,W] image.

    padding = (left, right, top, bottom)
    """
    left, right, top, bottom = padding

    height = image.shape[-2]
    width = image.shape[-1]

    y_end = height - bottom if bottom > 0 else height
    x_end = width - right if right > 0 else width

    return image[:, top:y_end, left:x_end]

# -----------------------------------------------------------------------------
# Image loading and padding
# -----------------------------------------------------------------------------

def load_image_tensor(path: Path) -> torch.Tensor:
    """
    Load an image as a float32 tensor in [C, H, W] format.

    RGB images are returned as 3-channel tensors.
    """

    with Image.open(path) as image:
        image = image.convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()

    return tensor


def pad_to_kernel_size(
    image: torch.Tensor,
    kernel_size: int,
    mode: str = "reflect",
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """
    Pad [C, H, W] so H and W are divisible by kernel_size.

    Returns:
        padded_image
        (left, right, top, bottom)
    """

    if image.ndim != 3:
        raise ValueError(
            f"Expected [C,H,W], got shape {tuple(image.shape)}"
        )

    _, height, width = image.shape

    target_height = (
        (height + kernel_size - 1) // kernel_size
    ) * kernel_size

    target_width = (
        (width + kernel_size - 1) // kernel_size
    ) * kernel_size

    pad_height = target_height - height
    pad_width = target_width - width

    # Distribute padding approximately equally.
    top = pad_height // 2
    bottom = pad_height - top

    left = pad_width // 2
    right = pad_width - left

    if pad_height == 0 and pad_width == 0:
        return image, (0, 0, 0, 0)

    # torch.nn.functional.pad expects:
    # (left, right, top, bottom)
    padding = (
        left,
        right,
        top,
        bottom,
    )

    # Reflection padding requires the padding size to be
    # smaller than the corresponding input dimension.
    if mode == "reflect":
        if (
            left >= width
            or right >= width
            or top >= height
            or bottom >= height
        ):
            mode = "replicate"

    padded = F.pad(
        image.unsqueeze(0),
        padding,
        mode=mode,
    ).squeeze(0)

    return padded, padding

def extract_patches(
    image: torch.Tensor,
    kernel_size: int,
) -> torch.Tensor:
    """
    Convert [C,H,W] into non-overlapping patches.

    Returns:
        [N, C, kernel_size, kernel_size]
    """

    if image.ndim != 3:
        raise ValueError(
            f"Expected [C,H,W], got {tuple(image.shape)}"
        )

    channels, height, width = image.shape

    if height % kernel_size != 0:
        raise ValueError(
            f"Height {height} is not divisible by {kernel_size}"
        )

    if width % kernel_size != 0:
        raise ValueError(
            f"Width {width} is not divisible by {kernel_size}"
        )

    patches = image.unfold(
        1,
        kernel_size,
        kernel_size,
    ).unfold(
        2,
        kernel_size,
        kernel_size,
    )

    # [C, nH, nW, K, K]
    patches = patches.permute(
        1,
        2,
        0,
        3,
        4,
    ).contiguous()

    # [N, C, K, K]
    patches = patches.view(
        -1,
        channels,
        kernel_size,
        kernel_size,
    )

    return patches

class LOLv2PatchDataset(Dataset):

    def __init__(
        self,
        input_dir: Path,
        gt_dir: Path,
        kernel_size: int,
    ):
        self.input_dir = Path(input_dir)
        self.gt_dir = Path(gt_dir)
        self.kernel_size = kernel_size

        extensions = {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff",
            ".webp",
        }

        input_files = {
            p.stem: p
            for p in self.input_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in extensions
        }

        gt_files = {
            p.stem: p
            for p in self.gt_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in extensions
        }

        common = sorted(
            set(input_files) & set(gt_files)
        )

        if not common:
            raise RuntimeError(
                f"No matching image pairs found:\n"
                f"Input: {self.input_dir}\n"
                f"GT:    {self.gt_dir}"
            )

        missing_input = sorted(
            set(gt_files) - set(input_files)
        )

        missing_gt = sorted(
            set(input_files) - set(gt_files)
        )

        if missing_input:
            logger.warning(
                "%d GT images have no input image.",
                len(missing_input),
            )

        if missing_gt:
            logger.warning(
                "%d input images have no GT image.",
                len(missing_gt),
            )

        self.pairs = [
            (input_files[key], gt_files[key])
            for key in common
        ]

        logger.info(
            "Found %d image pairs in %s",
            len(self.pairs),
            self.input_dir,
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        input_path, gt_path = self.pairs[index]

        input_image = load_image_tensor(input_path)
        gt_image = load_image_tensor(gt_path)

        if input_image.shape != gt_image.shape:
            raise ValueError(
                f"Input/GT shape mismatch:\n"
                f"{input_path}: {tuple(input_image.shape)}\n"
                f"{gt_path}:    {tuple(gt_image.shape)}"
            )

        # ---------------------------------------------------------
        # Pad BOTH images identically.
        # ---------------------------------------------------------

        input_image, padding = pad_to_kernel_size(
            input_image,
            self.kernel_size,
            PADDING_MODE,
        )

        gt_image, gt_padding = pad_to_kernel_size(
            gt_image,
            self.kernel_size,
            PADDING_MODE,
        )

        if padding != gt_padding:
            raise RuntimeError(
                "Input and GT received different padding."
            )

        # ---------------------------------------------------------
        # Extract corresponding patches.
        # ---------------------------------------------------------

        input_patches = extract_patches(
            input_image,
            self.kernel_size,
        )

        gt_patches = extract_patches(
            gt_image,
            self.kernel_size,
        )

        if input_patches.shape != gt_patches.shape:
            raise RuntimeError(
                "Input and GT patch shapes do not match."
            )

        return {
            "input": input_patches,
            "gt": gt_patches,
            "image_id": input_path.stem,
            "input_path": str(input_path),
            "gt_path": str(gt_path),
            "original_size": (
                input_image.shape[1] - padding[2] - padding[3],
                input_image.shape[2] - padding[0] - padding[1],
            ),
            "padded_size": (
                input_image.shape[1],
                input_image.shape[2],
            ),
            "padding": padding,
        }

def reconstruct_from_patches(
    patches: torch.Tensor,
    height: int,
    width: int,
    kernel_size: int,
) -> torch.Tensor:
    """
    Reconstruct [N,C,K,K] patches into [C,H,W].
    """

    if patches.ndim != 4:
        raise ValueError(
            f"Expected [N,C,K,K], got {tuple(patches.shape)}"
        )

    n_patches, channels, kh, kw = patches.shape

    if kh != kernel_size or kw != kernel_size:
        raise ValueError(
            "Patch dimensions do not match kernel size."
        )

    n_rows = height // kernel_size
    n_cols = width // kernel_size

    expected = n_rows * n_cols

    if n_patches != expected:
        raise ValueError(
            f"Expected {expected} patches but received "
            f"{n_patches}."
        )

    patches = patches.view(
        n_rows,
        n_cols,
        channels,
        kernel_size,
        kernel_size,
    )

    rows = []

    for r in range(n_rows):
        rows.append(
            torch.cat(
                [
                    patches[r, c]
                    for c in range(n_cols)
                ],
                dim=2,
            )
        )

    image = torch.cat(
        rows,
        dim=1,
    )

    return image

def tensor_to_display_image(
    tensor: torch.Tensor,
) -> np.ndarray:
    """
    Convert [C,H,W] tensor to numpy [H,W,C].
    """

    tensor = tensor.detach().float().cpu()

    if CLAMP_OUTPUT:
        tensor = tensor.clamp(0.0, 1.0)

    image = tensor.permute(
        1,
        2,
        0,
    ).numpy()

    return image


def save_prediction_visualization(
    input_image: torch.Tensor,
    prediction: torch.Tensor,
    gt_image: torch.Tensor,
    image_id: str,
    output_dir: Path,
    epoch: int,
    image_number: int,
):
    """
    Save INPUT / PREDICTION / GT for one source image.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_np = tensor_to_display_image(
        input_image
    )

    prediction_np = tensor_to_display_image(
        prediction
    )

    gt_np = tensor_to_display_image(
        gt_image
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 6),
    )

    axes[0].imshow(input_np)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(prediction_np)
    axes[1].set_title("Prediction")
    axes[1].axis("off")

    axes[2].imshow(gt_np)
    axes[2].set_title("Ground Truth")
    axes[2].axis("off")

    fig.suptitle(
        f"Epoch {epoch} | Image {image_number} | {image_id}"
    )

    fig.tight_layout()

    output_file = (
        output_dir
        / f"image_{image_number:06d}_{image_id}.png"
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

def save_transient_visualization(
    input_image,
    noise,
    initial_clean,
    correction,
    prediction,
    gt_image,
    image_id,
    output_dir,
    epoch,
    image_number,
    saturated
):
    """
    Save the complete VTRM reconstruction pipeline:

        Input
          ↓
        Noise
          ↓
        Initial Clean
          ↓
        Correction
          ↓
        Final Clean
          ↓
        Ground Truth
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_np = tensor_to_display_image(input_image)
    noise_np = tensor_to_display_image(noise)
    initial_clean_np = tensor_to_display_image(initial_clean)
    correction_np = tensor_to_display_image(correction)
    prediction_np = tensor_to_display_image(prediction)
    gt_np = tensor_to_display_image(gt_image)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 12),
    )

    axes[0, 0].imshow(input_np)
    axes[0, 0].set_title("Input (Low-Light)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(noise_np)
    axes[0, 1].set_title("Estimated Noise")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(initial_clean_np)
    axes[0, 2].set_title("Initial Clean")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(correction_np)
    axes[1, 0].set_title("Decoder Correction")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(prediction_np)
    axes[1, 1].set_title("Final Prediction")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(gt_np)
    axes[1, 2].set_title("Ground Truth")
    axes[1, 2].axis("off")

    fig.suptitle(
        f"Epoch {epoch} | Image {image_number} | {image_id}",
        fontsize=16,
    )

    fig.tight_layout()

    output_file = (
        output_dir
        / f"{'saturated_' if saturated else ''}image_{image_number:06d}_{image_id}_transient.png"
    )

    # output_file.parent.mkdir(
    #     parents=True,
    #     exist_ok=True,
    # )

    fig.savefig(
        output_file,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

def tensor_to_residual_image(
    tensor: torch.Tensor,
) -> np.ndarray:
    """
    Convert a residual tensor [C,H,W] into a displayable
    image using symmetric normalization around zero.
    """

    tensor = tensor.detach().float().cpu()

    max_abs = tensor.abs().max()

    if max_abs > 0:
        tensor = tensor / max_abs

    tensor = (tensor + 1.0) / 2.0

    tensor = tensor.clamp(0.0, 1.0)

    return tensor.permute(1, 2, 0).numpy()

def charbonnier_loss(pred, target, eps=1e-3):
    """
    Charbonnier loss:
        sqrt((pred - target)^2 + eps^2)
    """
    return torch.sqrt(
        (pred - target) ** 2 + eps ** 2
    ).mean()

def lab_chroma_loss(pred, target):
    """
    Compare perceptual chroma (colourfulness) in CIELAB.

    Inputs:
        pred, target: [B, 3, H, W], RGB in [0, 1]

    Returns:
        Scalar chroma loss.
    """

    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    pred_lab = rgb_to_lab(pred)
    target_lab = rgb_to_lab(target)

    # Normalise a,b from approximately [-128, 127]
    a_pred = pred_lab[:, 1:2] / 128.0
    b_pred = pred_lab[:, 2:3] / 128.0

    a_target = target_lab[:, 1:2] / 128.0
    b_target = target_lab[:, 2:3] / 128.0

    chroma_pred = torch.sqrt(
        a_pred ** 2 + b_pred ** 2 + 1e-8
    )

    chroma_target = torch.sqrt(
        a_target ** 2 + b_target ** 2 + 1e-8
    )

    return F.l1_loss(
        chroma_pred,
        chroma_target,
    )

def soft_histogram(x, bins=64, min_val=0.0, max_val=1.0, sigma=0.01):
    """
    Differentiable soft histogram.
    x: [B, C, H, W]
    returns: [B, C, bins]
    """
    device = x.device

    centers = torch.linspace(
        min_val,
        max_val,
        bins,
        device=device,
        dtype=x.dtype,
    )

    x = x.flatten(2).unsqueeze(-1)       # [B, C, N, 1]
    centers = centers.view(1, 1, 1, bins)

    weights = torch.exp(
        -0.5 * ((x - centers) / sigma) ** 2
    )

    hist = weights.sum(dim=2)

    # Normalise each channel
    hist = hist / (hist.sum(dim=-1, keepdim=True) + 1e-8)

    return hist

def histogram_loss(pred, target, bins=64):
    pred_hist = soft_histogram(pred, bins=bins)
    target_hist = soft_histogram(target, bins=bins)

    return F.l1_loss(pred_hist, target_hist)

def chroma_histogram_loss(
    pred,
    target,
    bins=64,
    sigma=0.01,
):
    """
    Compare the distribution of perceptual chroma.

    Inputs:
        pred, target: [B, 3, H, W], RGB in [0, 1]

    Returns:
        Scalar chroma-histogram loss.
    """

    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    pred_lab = rgb_to_lab(pred)
    target_lab = rgb_to_lab(target)

    # Normalised a,b
    a_pred = pred_lab[:, 1:2] / 128.0
    b_pred = pred_lab[:, 2:3] / 128.0

    a_target = target_lab[:, 1:2] / 128.0
    b_target = target_lab[:, 2:3] / 128.0

    # Perceptual chroma
    chroma_pred = torch.sqrt(
        a_pred ** 2
        + b_pred ** 2
        + 1e-8
    )

    chroma_target = torch.sqrt(
        a_target ** 2
        + b_target ** 2
        + 1e-8
    )

    # Chroma is approximately [0, 1] after normalisation.
    pred_hist = soft_histogram(
        chroma_pred,
        bins=bins,
        min_val=0.0,
        max_val=1.0,
        sigma=sigma,
    )

    target_hist = soft_histogram(
        chroma_target,
        bins=bins,
        min_val=0.0,
        max_val=1.0,
        sigma=sigma,
    )

    return F.l1_loss(
        pred_hist,
        target_hist,
    )


def perceptual_colour_loss(pred, target):
    """
    Colour-aware loss using CIELAB.

    Returns:
        L_ab      : chromatic accuracy
        L_chroma  : colourfulness/saturation accuracy
    """

    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)

    pred_lab = rgb_to_lab(pred)
    target_lab = rgb_to_lab(target)

    # ---------------------------------------------------------
    # Chromatic coordinates
    # ---------------------------------------------------------

    a_pred = pred_lab[:, 1:2] / 128.0
    b_pred = pred_lab[:, 2:3] / 128.0

    a_target = target_lab[:, 1:2] / 128.0
    b_target = target_lab[:, 2:3] / 128.0

    # ---------------------------------------------------------
    # Hue / chromaticity
    # ---------------------------------------------------------

    L_ab = F.l1_loss(
        torch.cat([a_pred, b_pred], dim=1),
        torch.cat([a_target, b_target], dim=1),
    )

    # ---------------------------------------------------------
    # Chroma / colourfulness
    # ---------------------------------------------------------

    chroma_pred = torch.sqrt(
        a_pred ** 2
        + b_pred ** 2
        + 1e-8
    )

    chroma_target = torch.sqrt(
        a_target ** 2
        + b_target ** 2
        + 1e-8
    )

    L_chroma = F.l1_loss(
        chroma_pred,
        chroma_target,
    )

    return L_ab, L_chroma

def restoration_loss(pred, target, ssim, lpips_value):
    # -----------------------------------------
    # Structural similarity
    # -----------------------------------------
    L_ssim = 1.0 - ssim

    # -----------------------------------------
    # Robust pixel reconstruction
    # -----------------------------------------
    L_charb = charbonnier_loss(
        pred,
        target,
    )

    # -----------------------------------------
    # High-frequency structure
    # -----------------------------------------
    L_edge = F.l1_loss(
        sobel(pred),
        sobel(target),
    )

 
    # -----------------------------------------
    # Total
    # -----------------------------------------
    loss = (
        SSIM_WEIGHT * L_ssim
        + CHARB_WEIGHT * L_charb
        + EDGE_WEIGHT * L_edge
        + LPIPS_WEIGHT * lpips_value
    )

    return (
        loss,
        L_ssim,
        L_charb,
        L_edge,
        lpips_value
    )

def saturation_loss(pred, target):
    # -----------------------------------------
    # Mean absolute error
    # -----------------------------------------
    L_mae = F.l1_loss(
        pred,
        target,
    )

    # -----------------------------------------
    # Mean squared error
    # -----------------------------------------
    L_mse = F.mse_loss(
        pred,
        target,
    )

    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)

    pred_lab = rgb_to_lab(pred)
    target_lab = rgb_to_lab(target)

    a_pred = pred_lab[:, 1:2] / 128.0
    b_pred = pred_lab[:, 2:3] / 128.0

    a_target = target_lab[:, 1:2] / 128.0
    b_target = target_lab[:, 2:3] / 128.0

    # Chroma
    chroma_pred = torch.sqrt(
        a_pred ** 2 + b_pred ** 2 + 1e-8
    )

    chroma_target = torch.sqrt(
        a_target ** 2 + b_target ** 2 + 1e-8
    )

    # Direct chroma error
    L_chroma = F.l1_loss(
        chroma_pred,
        chroma_target
    )

    # Hue / chromatic coordinate error
    L_ab = F.l1_loss(
        torch.cat([a_pred, b_pred], dim=1),
        torch.cat([a_target, b_target], dim=1)
    )

    # Chroma histogram
    pred_hist = soft_histogram(
        chroma_pred,
        bins=64,
        min_val=0,
        max_val=1,
        sigma=0.01
    )

    target_hist = soft_histogram(
        chroma_target,
        bins=64,
        min_val=0,
        max_val=1,
        sigma=0.01
    )

    # CDF instead of raw histogram distance
    pred_cdf = pred_hist.cumsum(dim=-1)
    target_cdf = target_hist.cumsum(dim=-1)

    L_chroma_hist = F.l1_loss(
        pred_cdf,
        target_cdf
    )

    # -----------------------------------------
    # Total
    # -----------------------------------------
    loss = (
        MAE_WEIGHT * L_mae
        + MSE_WEIGHT * L_mse
        + HIST_WEIGHT * L_chroma_hist
        + COLOUR_WEIGHT * L_ab
        + CHROMA_WEIGHT * L_chroma
    )

    return (
        loss,
        L_mae,
        L_mse,
        L_chroma_hist,
        L_ab,
        L_chroma
    )


def train_one_epoch(
    model_restoration,
    model_saturation,
    ssim_obj,
    lpips_obj,
    dataloader,
    optimizer,
    device,
    epoch,
):
    model_restoration.train()
    model_saturation.train()

    running_restoration = 0.0
    running_saturation = 0.0
    running_mse = 0.0
    running_ssim = 0.0
    running_charb = 0.0
    running_edge = 0.0
    running_hist = 0.0
    running_colour = 0.0
    running_lpips = 0.0
    running_mae = 0.0
    running_chroma = 0.0

    processed_images = 0

    for batch_index, batch in enumerate(dataloader):

        input_patches = batch["input"].squeeze(0)
        gt_patches = batch["gt"].squeeze(0)

        input_patches = input_patches.to(
            device,
            non_blocking=True,
        )

        gt_patches = gt_patches.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        # -------------------------------------------------------------
        # Process patches
        # -------------------------------------------------------------

        predictions_restoration = []
        initial_cleans_restoration = []
        noises_restoration = []
        corrections_restoration = []

        predictions_saturation = []
        initial_cleans_saturation = []
        noises_saturation = []
        corrections_saturation = []

        total_patch_loss_restoration = 0.0
        total_patch_loss_saturation = 0.0
        total_patch_mse = 0.0
        total_patch_ssim = 0.0
        total_patch_charb = 0.0
        total_patch_edge = 0.0
        total_patch_hist = 0.0
        total_patch_colour = 0.0
        total_patch_lpips = 0.0
        total_patch_mae = 0.0
        total_patch_chroma = 0.0

        num_patches = input_patches.shape[0]

        for patch_start in range(0, num_patches, PATCH_BATCH_SIZE):

            patch_end = min(
                patch_start + PATCH_BATCH_SIZE,
                num_patches,
            )

            input_batch = input_patches[
                patch_start:patch_end
            ]

            gt_batch = gt_patches[
                patch_start:patch_end
            ]

            restored, initial_clean_restoration, noise_restoration, correction_restoration = model_restoration(input_batch)
            saturation_adjusted, initial_clean_saturation, noise_saturation, correction_saturation = model_saturation(restored)

            prediction_restored = restored
            prediction_saturation = saturation_adjusted

            #Calculate restoraion loss
            loss_restoration, L_simm, L_charb, L_edge, L_lpips = restoration_loss(
                                                                        prediction_restored,
                                                                        gt_batch,
                                                                        ssim_obj(prediction_restored, gt_batch),
                                                                        lpips_obj(prediction_restored, gt_batch)
                                                                    )

            #Calculate saturation loss
            loss_saturation, L_mae, L_mse, L_chroma_hist, L_ab, L_chroma = saturation_loss(
                prediction_saturation,
                gt_batch,
            )

            predictions_restoration.append(
                prediction_restored.detach()
            )

            predictions_saturation.append(
                prediction_saturation.detach()
            )   

            initial_cleans_restoration.append(
                initial_clean_restoration.detach()
            )

            noises_restoration.append(
                noise_restoration.detach()
            )

            corrections_restoration.append(
                correction_restoration.detach()
            )

            initial_cleans_saturation.append(
                initial_clean_saturation.detach()
            )

            noises_saturation.append(
                noise_saturation.detach()
            )

            corrections_saturation.append(
                correction_saturation.detach()
            )

            total_patch_loss_restoration += loss_restoration.item()
            total_patch_loss_saturation += loss_saturation.item()
            total_patch_mse += L_mse.item()
            total_patch_ssim += L_simm.item()
            total_patch_charb += L_charb.item()
            total_patch_edge += L_edge.item()
            total_patch_mse += L_mse.item()
            total_patch_hist += L_chroma_hist.item()
            total_patch_colour += L_ab.item()
            total_patch_lpips += L_lpips.item()
            total_patch_mae += L_mae.item()
            total_patch_chroma += L_chroma.item()
        # -------------------------------------------------------------
        # Gradient clipping
        # -------------------------------------------------------------

        if GRADIENT_CLIP_NORM is not None:
            torch.nn.utils.clip_grad_norm_(
                model_restoration.parameters(),
                GRADIENT_CLIP_NORM,
            )
            torch.nn.utils.clip_grad_norm_(
                                model_saturation.parameters(),
                            GRADIENT_CLIP_NORM,
                        )

        optimizer.step()

        # -------------------------------------------------------------
        # Statistics
        # -------------------------------------------------------------

        image_restoration_loss = total_patch_loss_restoration / max(
            len(predictions_restoration),
            1,
        )

        image_saturation_loss = total_patch_loss_saturation / max(
            len(predictions_saturation),
            1,
        )

        image_ssim = total_patch_ssim / max(
            len(predictions_restoration),
            1,
        )

        image_charb = total_patch_charb / max(
            len(predictions_restoration),
            1,
        )

        image_edge = total_patch_edge / max(
            len(predictions_restoration),
            1,
        )

        image_hist = total_patch_hist / max(
            len(predictions_saturation),
            1,
        )

        image_colour = total_patch_colour / max(
            len(predictions_saturation),
            1,
        )

        image_lpips = total_patch_lpips / max(
            len(predictions_restoration),
            1,
        )

        image_mae = total_patch_mae / max(  
            len(predictions_saturation),
            1,
        )

        image_chroma = total_patch_chroma / max(
            len(predictions_saturation),
            1,
        )

        image_mse = total_patch_mse / max(
            len(predictions_saturation),
            1,
        )

        running_restoration += image_restoration_loss
        running_saturation += image_saturation_loss
        running_ssim += image_ssim
        running_charb += image_charb
        running_edge += image_edge
        running_hist += image_hist
        running_colour += image_colour
        running_lpips += image_lpips
        running_mae += image_mae
        running_chroma += image_chroma
        running_mse += image_mse
        processed_images += 1

        # -------------------------------------------------------------
        # Reconstruct complete images
        # -------------------------------------------------------------

        prediction_restoration = torch.cat(
            predictions_restoration,
            dim=0,
        )

        prediction_saturation = torch.cat(
            predictions_saturation,
            dim=0,
        )

        initial_clean_restored = torch.cat(
            initial_cleans_restoration,
            dim=0,
        )

        initial_clean_saturated = torch.cat(
            initial_cleans_saturation,
            dim=0,
        )

        noise_restored = torch.cat(
            noises_restoration,
            dim=0,
        )

        noise_saturated = torch.cat(
            noises_saturation,
            dim=0,
        )

        correction_restored = torch.cat(
            corrections_restoration,
            dim=0,
        )

        correction_saturated = torch.cat(
            corrections_saturation,
            dim=0,
        )

        # Padding metadata must be obtained BEFORE cropping.
        padding = tuple(
            int(x[0])
            for x in batch["padding"]
        )

        padded_height = batch["padded_size"][0][0]
        padded_width = batch["padded_size"][1][0]

        # Reconstruct every transient stage from patches.
        reconstructed_input = reconstruct_from_patches(
            input_patches,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        reconstructed_prediction = reconstruct_from_patches(
            prediction_restoration,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        saturated_prediction = reconstruct_from_patches(
            prediction_saturation,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        reconstructed_initial_clean = reconstruct_from_patches(
            initial_clean_restored,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        saturated_initial_clean = reconstruct_from_patches(
            initial_clean_saturated,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        reconstructed_noise = reconstruct_from_patches(
            noise_restored,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        saturated_noise = reconstruct_from_patches(
            noise_saturated,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        reconstructed_correction = reconstruct_from_patches(
            correction_restored,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        saturated_correction = reconstruct_from_patches(
            correction_saturated,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        reconstructed_gt = reconstruct_from_patches(
            gt_patches,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        saturated_gt = reconstruct_from_patches(
            gt_patches,
            padded_height,
            padded_width,
            PATCH_SIZE,
        )

        # -------------------------------------------------------------
        # Remove padding
        # -------------------------------------------------------------

        reconstructed_input = crop_padding(
            reconstructed_input,
            padding,
        )

        reconstructed_prediction = crop_padding(
            reconstructed_prediction,
            padding,
        )

        saturated_prediction = crop_padding(
            saturated_prediction,
            padding,
        )

        reconstructed_initial_clean = crop_padding(
            reconstructed_initial_clean,
            padding,
        )

        saturated_initial_clean = crop_padding(
            saturated_initial_clean,
            padding,
        )

        reconstructed_noise = crop_padding(
            reconstructed_noise,
            padding,
        )

        saturated_noise = crop_padding(
            saturated_noise,
            padding,
        )

        reconstructed_correction = crop_padding(
            reconstructed_correction,
            padding,
        )

        saturated_correction = crop_padding(
            saturated_correction,
            padding,
        )

        saturated_gt = crop_padding(
            saturated_gt,
            padding,
        )

        reconstructed_gt = crop_padding(
            reconstructed_gt,
            padding,
        )
        # -------------------------------------------------------------
        # Visualization
        # -------------------------------------------------------------
        if processed_images % 100 == 0:
            checkpoint_start = (
                ((processed_images - 1) // 100) * 100 + 1
            )

            checkpoint_end = checkpoint_start + 99

            checkpoint_dir = (
                VISUALIZATION_DIR
                / f"epoch_{epoch:03d}"
            )

            save_transient_visualization(
                reconstructed_input,
                reconstructed_noise,
                reconstructed_initial_clean,
                reconstructed_correction,
                reconstructed_prediction,
                reconstructed_gt,
                batch["image_id"][0],
                checkpoint_dir,
                epoch,
                processed_images,
                False
            )

            save_transient_visualization(
                reconstructed_prediction,
                saturated_noise,
                saturated_initial_clean,
                saturated_correction,
                saturated_prediction,
                saturated_gt,
                batch["image_id"][0],
                checkpoint_dir,
                epoch,
                processed_images,
                True
            )

        # -------------------------------------------------------------
        # Logging
        # -------------------------------------------------------------

        if (
            batch_index % 100 == 0
            or processed_images == len(dataloader)
        ):
            logger.info(
                "\nTRAIN | Epoch %d | Image %d/%d |\n"
                "Loss Restoration %.6f | SSIM %.6f | CHARB %.6f | EDGE %.6f | LPIPS %.6f |\n"
                "Loss Saturation %.6f | MSE %.6f| HIST_CHROMA %.6f | COLOUR_AB %.6f | CHROMA %.6f | MAE %.6f",
                epoch,
                processed_images,
                len(dataloader),
                image_restoration_loss,
                image_ssim,
                image_charb,
                image_edge,
                image_lpips,
                image_saturation_loss,
                image_mse,
                image_hist,
                image_colour,
                image_chroma,
                image_mae
            )

    return {
        "restoration_loss": running_restoration / max(processed_images, 1),
        "saturation_loss": running_saturation / max(processed_images, 1),
        "mse": running_mse / max(processed_images, 1),
        "ssim": running_ssim / max(processed_images, 1),
        "charb": running_charb / max(processed_images, 1),
        "edge": running_edge / max(processed_images, 1),
        "hist": running_hist / max(processed_images, 1),
        "colour": running_colour / max(processed_images, 1),
        "lpips": running_lpips / max(processed_images, 1),
        "mae": running_mae / max(processed_images, 1),
        "chroma": running_chroma / max(processed_images, 1),
    }

@torch.no_grad()
def evaluate(
    model_restoration,
    model_saturation,
    ssim_obj,
    lpips_obj,
    dataloader,
    device,
    split_name,
    epoch=None,
    visualize=False,
):
    model_restoration.eval()
    model_saturation.eval()

    running_restoration = 0.0
    running_saturation = 0.0
    running_mse = 0.0
    running_ssim = 0.0
    running_charb = 0.0
    running_edge = 0.0
    running_hist = 0.0
    running_colour = 0.0
    running_lpips = 0.0
    running_mae = 0.0
    running_chroma = 0.0
    processed_images = 0

    for batch_index, batch in enumerate(dataloader):

        input_patches = batch["input"].squeeze(0)
        gt_patches = batch["gt"].squeeze(0)

        input_patches = input_patches.to(
            device,
            non_blocking=True,
        )

        gt_patches = gt_patches.to(
            device,
            non_blocking=True,
        )

        predictions_restoration = []
        predictions_saturation = []
        initial_cleans_restoration = []
        initial_cleans_saturation = []
        noises_restoration = []
        noises_saturation = []
        corrections_restoration = []
        corrections_saturation = []

        image_loss_restoration = 0.0
        image_loss_saturation = 0.0
        image_mse = 0.0
        image_ssim = 0.0
        image_hist = 0.0
        image_colour = 0.0
        image_charb = 0.0
        image_edge = 0.0
        image_lpips = 0.0
        image_mae = 0.0
        image_chroma = 0.0

        num_patches = input_patches.shape[0]

        for patch_start in range(
            0,
            num_patches,
            PATCH_BATCH_SIZE,
        ):

            patch_end = min(
                patch_start + PATCH_BATCH_SIZE,
                num_patches,
            )

            input_batch = input_patches[
                patch_start:patch_end
            ]

            gt_batch = gt_patches[
                patch_start:patch_end
            ]

            restored, initial_clean_restored, noise_restored, correction_restored = model_restoration(input_batch)
            saturated, initial_clean_saturated, noise_saturated, correction_saturated = model_saturation(restored)

            prediction_restoration = restored
            prediction_saturation = saturated

            ssim_value = ssim_obj(
                prediction_restoration,
                gt_batch,
            )

            lpips_value = lpips_obj(
                prediction_restoration,
                gt_batch,
            )

            loss_restoration, L_ssim, L_charb, L_edge, L_lpips = restoration_loss(
                prediction_restoration,
                gt_batch,
                ssim_value,
                lpips_value=lpips_value
            )

            loss_saturation, L_mae, L_mse, L_chroma_hist, L_ab, L_chroma = saturation_loss(
                prediction_saturation,
                gt_batch,
            )


            predictions_restoration.append(
                prediction_restoration.detach()
            )

            predictions_saturation.append(
                prediction_saturation.detach()
            )

            initial_cleans_restoration.append(
                initial_clean_restored.detach()
            )

            initial_cleans_saturation.append(
                initial_clean_saturated.detach()
            )

            noises_restoration.append(
                noise_restored.detach()
            )

            noises_saturation.append(
                noise_saturated.detach()
            )

            corrections_restoration.append(
                correction_restored.detach()
            )

            corrections_saturation.append(
                correction_saturated.detach()
            )

            image_loss_restoration += loss_restoration.item()
            image_loss_saturation += loss_saturation.item()
            image_mse += L_mse.item()
            image_ssim += ssim_value.item()
            image_hist += L_chroma_hist.item()
            image_colour += L_ab.item()
            image_chroma += L_chroma.item()
            image_charb += L_charb.item()
            image_edge += L_edge.item()
            image_lpips += lpips_value.item()
            image_mae += L_mae.item()
        num_patch_batches = max(len(predictions_restoration), 1)

        image_loss_restoration /= num_patch_batches
        image_loss_saturation /= num_patch_batches
        image_mse /= num_patch_batches
        image_ssim /= num_patch_batches
        image_lpips /= num_patch_batches
        image_mae /= num_patch_batches

        running_restoration += image_loss_restoration
        running_saturation += image_loss_saturation
        running_mse += image_mse
        running_ssim += image_ssim
        running_lpips += image_lpips
        running_mae += image_mae
        running_hist += image_hist
        running_colour += image_colour
        running_charb += image_charb
        running_edge += image_edge
        running_chroma += image_chroma

        processed_images += 1

        # -------------------------------------------------------------
        # Optional visualization
        # -------------------------------------------------------------

        if visualize:

            # -------------------------------------------------------------
            # Reconstruct complete images
            # -------------------------------------------------------------

            prediction_restored = torch.cat(
                predictions_restoration,
                dim=0,
            )
            prediction_saturated = torch.cat(
                predictions_saturation,
                dim=0,
            )

            initial_clean_restored = torch.cat(
                initial_cleans_restoration,
                dim=0,
            )

            initial_clean_saturated = torch.cat(
                initial_cleans_saturation,
                dim=0,
            )

            noise_restored = torch.cat(
                noises_restoration,
                dim=0,
            )

            noise_saturated = torch.cat(
                noises_saturation,
                dim=0,
            )

            correction_restored = torch.cat(
                corrections_restoration,
                dim=0,
            )

            correction_saturated = torch.cat(
                corrections_saturation,
                dim=0,
            )

            # Padding metadata must be obtained BEFORE cropping.
            padding = tuple(
                int(x[0])
                for x in batch["padding"]
            )

            padded_height = batch["padded_size"][0][0]
            padded_width = batch["padded_size"][1][0]

            # Reconstruct every transient stage from patches.
            reconstructed_input = reconstruct_from_patches(
                input_patches,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            reconstructed_prediction = reconstruct_from_patches(
                prediction_restored,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            saturated_prediction = reconstruct_from_patches(
                prediction_saturated,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            reconstructed_initial_clean = reconstruct_from_patches(
                initial_clean_restored,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            saturated_initial_clean = reconstruct_from_patches(
                initial_clean_saturated,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            reconstructed_noise = reconstruct_from_patches(
                noise_restored,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            saturated_noise = reconstruct_from_patches(
                noise_saturated,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            reconstructed_correction = reconstruct_from_patches(
                correction_restored,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            saturated_correction = reconstruct_from_patches(
                correction_saturated,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            reconstructed_gt = reconstruct_from_patches(
                gt_patches,
                padded_height,
                padded_width,
                PATCH_SIZE,
            )

            # -------------------------------------------------------------
            # Remove padding
            # -------------------------------------------------------------

            reconstructed_input = crop_padding(
                reconstructed_input,
                padding,
            )

            reconstructed_prediction = crop_padding(
                reconstructed_prediction,
                padding,
            )

            saturated_prediction = crop_padding(
                saturated_prediction,
                padding,
            )

            reconstructed_initial_clean = crop_padding(
                reconstructed_initial_clean,
                padding,
            )

            saturated_initial_clean = crop_padding(
                saturated_initial_clean,
                padding,
            )

            reconstructed_noise = crop_padding(
                reconstructed_noise,
                padding,
            )

            saturated_noise = crop_padding(
                saturated_noise,
                padding,
            )

            reconstructed_correction = crop_padding(
                reconstructed_correction,
                padding,
            )
            saturated_correction = crop_padding(
                saturated_correction,
                padding,
            )

            reconstructed_gt = crop_padding(
                reconstructed_gt,
                padding,
            )

            checkpoint_dir = (
                VISUALIZATION_DIR
                / f"epoch_{epoch:03d}"
                / f"images_val_{patch_start}_{patch_end}"
            )
            
            save_transient_visualization(
                reconstructed_input,
                reconstructed_noise,
                reconstructed_initial_clean,
                reconstructed_correction,
                reconstructed_prediction,
                reconstructed_gt,
                batch["image_id"][0],
                checkpoint_dir,
                epoch,
                processed_images,
                False
            )

            save_transient_visualization(
                reconstructed_prediction,
                saturated_noise,
                saturated_initial_clean,
                saturated_correction,
                saturated_prediction,
                reconstructed_gt,
                batch["image_id"][0],
                checkpoint_dir,
                epoch,
                processed_images,
                True
            )

        if (
            batch_index % 10 == 0
            or processed_images == len(dataloader)
        ):
            logger.info(
                    "\nVAL | Epoch %d | Image %d/%d |\n"
                    "Loss Restoration %.6f | SSIM %.6f | CHARB %.6f | EDGE %.6f | LPIPS %.6f |\n"
                    "Loss Saturation %.6f | MSE %.6f| HIST_CHROMA %.6f | COLOUR_AB %.6f | CHROMA %.6f | MAE %.6f",
                    epoch,
                    processed_images,
                    len(dataloader),
                    image_loss_restoration,
                    image_ssim,
                    image_charb,
                    image_edge,
                    image_lpips,
                    image_loss_saturation,
                    image_mse,
                    image_hist,
                    image_colour,
                    image_chroma,
                    image_mae
                        )

    return {
        "restoration_loss": running_restoration / max(processed_images, 1),
        "saturation_loss": running_saturation / max(processed_images, 1),
        "mse": running_mse / max(processed_images, 1),
        "ssim": running_ssim / max(processed_images, 1),
        "hist": running_hist / max(processed_images, 1),
        "colour": running_colour / max(processed_images, 1),
        "charb": running_charb / max(processed_images, 1),
        "edge": running_edge / max(processed_images, 1),
        "mae": running_mae / max(processed_images, 1),
        "chroma": running_chroma / max(processed_images, 1),
    }


def run():

    # =========================================================================
    # Device
    # =========================================================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("=" * 80)
    logger.info("Starting LOLv2 training")
    logger.info("=" * 80)
    logger.info("Device: %s", device)

    if torch.cuda.is_available():
        logger.info(
            "GPU: %s",
            torch.cuda.get_device_name(0),
        )

    # =========================================================================
    # Reproducibility
    # =========================================================================

    random.seed(DATASET_SEED)
    np.random.seed(DATASET_SEED)
    torch.manual_seed(DATASET_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DATASET_SEED)

    # =========================================================================
    # Directories
    # =========================================================================

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VISUALIZATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =========================================================================
    # Datasets
    # =========================================================================

    logger.info("Loading datasets...")

    train_dataset = LOLv2PatchDataset(
        TRAIN_INPUT_DIR,
        TRAIN_GT_DIR,
        PATCH_SIZE,
    )

    val_dataset = LOLv2PatchDataset(
        VAL_INPUT_DIR,
        VAL_GT_DIR,
        PATCH_SIZE,
    )

    test_dataset = LOLv2PatchDataset(
        TEST_INPUT_DIR,
        TEST_GT_DIR,
        PATCH_SIZE,
    )

    logger.info(
        "Dataset sizes | Train: %d | Val: %d | Test: %d",
        len(train_dataset),
        len(val_dataset),
        len(test_dataset),
    )

    # =========================================================================
    # DataLoaders
    # =========================================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=NUM_WORKERS > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=NUM_WORKERS > 0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=NUM_WORKERS > 0,
    )

    # =========================================================================
    # Model
    # =========================================================================

    model_restoration = ImageVisionTRM(
        in_ch=3,
        target_ch=3,
        extrapolated_ch=8,
        kernel_size=VTRM_KERNEL_SIZE,
        K=3,
    ).to(device)

    model_saturation = ImageVisionTRM(
        in_ch=3,
        target_ch=3,
        extrapolated_ch=8,
        kernel_size=VTRM_KERNEL_SIZE,
        K=3,
    ).to(device)

    lpips_model = lpips.LPIPS(net="alex").to(device)
    lpips_model.eval()

    for p in lpips_model.parameters():
        p.requires_grad = False

    # =========================================================================
    # Metrics
    # =========================================================================

    ssim_metric = StructuralSimilarityIndexMeasure(
        data_range=1.0,
    ).to(device)

    # =========================================================================
    # Model statistics
    # =========================================================================

    num_params = sum(
        p.numel()
        for p in model_restoration.parameters()
    )

    param_bytes = sum(
        p.numel() * p.element_size()
        for p in model_restoration.parameters()
    )

    logger.info(
        "Parameters : %s (%.2fM)",
        f"{num_params:,}",
        num_params / 1e6,
    )

    logger.info(
        "Model size : %.2f MB",
        param_bytes / 1024**2,
    )

    # =========================================================================
    # Optimizer
    # =========================================================================

    optimizer = torch.optim.AdamW(
        list(model_restoration.parameters()) + list(model_saturation.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # =========================================================================
    # Training state
    # =========================================================================

    best_val_loss_restoration = float("inf")
    best_val_loss_saturation = float("inf")
    best_epoch = 0

    history = {
        "train": [],
        "val": [],
    }

    # =========================================================================
    # Training loop
    # =========================================================================

    for epoch in range(1, NUM_EPOCHS + 1):

        logger.info("")
        logger.info("=" * 80)
        logger.info(
            "EPOCH %d/%d",
            epoch,
            NUM_EPOCHS,
        )
        logger.info("=" * 80)

        # ---------------------------------------------------------------------
        # TRAIN
        # ---------------------------------------------------------------------

        train_metrics = train_one_epoch(
            model_restoration=model_restoration,
            model_saturation=model_saturation,
            ssim_obj=ssim_metric,
            lpips_obj=lpips_model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        logger.info(
            "TRAIN COMPLETE | "
            "Loss_Reconstruction %.6f | Loss_Saturation %.6f | MSE %.6f | SSIM %.6f",
            train_metrics["restoration_loss"],
            train_metrics["saturation_loss"],
            train_metrics["mse"],
            train_metrics["ssim"],
        )

        # ---------------------------------------------------------------------
        # VALIDATION
        # ---------------------------------------------------------------------

        val_metrics = evaluate(
            model_restoration=model_restoration,
            model_saturation=model_saturation,
            ssim_obj=ssim_metric,
            lpips_obj=lpips_model,
            dataloader=val_loader,
            device=device,
            split_name="val",
            epoch=epoch,
            visualize=False,
        )

        logger.info(
            "VAL COMPLETE | "
            "Loss_Reconstruction %.6f | Loss_Saturation %.6f | MSE %.6f | SSIM %.6f",
            val_metrics["restoration_loss"],
            val_metrics["saturation_loss"],
            val_metrics["mse"],
            val_metrics["ssim"],
        )

        history["train"].append(
            train_metrics
        )

        history["val"].append(
            val_metrics
        )

        # ---------------------------------------------------------------------
        # Save last checkpoint
        # ---------------------------------------------------------------------

        torch.save(
            {
                "epoch": epoch,
                "model_restoration_state_dict": model_restoration.state_dict(),
                "model_saturation_state_dict": model_saturation.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "best_val_loss_restoration": best_val_loss_restoration,
                "best_val_loss_saturation": best_val_loss_saturation,
                "config": {
                    "kernel_size": VTRM_KERNEL_SIZE,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "ssim_weight": SSIM_WEIGHT,
                    "charb_weight": CHARB_WEIGHT,
                    "edge_weight": EDGE_WEIGHT,
                    "hist_weight": HIST_WEIGHT,
                    "colour_weight": COLOUR_WEIGHT,
                },
            },
            LAST_CHECKPOINT,
        )

        # ---------------------------------------------------------------------
        # Save best model
        # ---------------------------------------------------------------------

        if val_metrics["restoration_loss"] < best_val_loss_restoration and val_metrics["saturation_loss"] < best_val_loss_saturation:

            best_val_loss_restoration = val_metrics["restoration_loss"]
            best_val_loss_saturation = val_metrics["saturation_loss"]
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_restoration_state_dict": model_restoration.state_dict(),
                    "model_saturation_state_dict": model_saturation.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                    "best_val_loss_restoration": best_val_loss_restoration,
                    "best_val_loss_saturation": best_val_loss_saturation,
                    "config": {
                        "kernel_size": VTRM_KERNEL_SIZE,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "weight_decay": WEIGHT_DECAY,
                        "ssim_weight": SSIM_WEIGHT,
                        "charb_weight": CHARB_WEIGHT,
                        "edge_weight": EDGE_WEIGHT,
                        "hist_weight": HIST_WEIGHT,
                        "colour_weight": COLOUR_WEIGHT,
                    },
                },
                BEST_CHECKPOINT,
            )

            logger.info(
                "NEW BEST MODEL | Epoch %d | Val Loss %.6f",
                epoch,
                best_val_loss_restoration,
            )

    # =========================================================================
    # Load best model
    # =========================================================================

    logger.info("")
    logger.info("=" * 80)
    logger.info(
        "Training complete. Best epoch: %d",
        best_epoch,
    )
    logger.info(
        "Best validation loss: %.6f",
        best_val_loss_restoration,
    )
    logger.info("=" * 80)

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=device,
    )

    model_restoration.load_state_dict(
        checkpoint["model_restoration_state_dict"]
    )

    model_saturation.load_state_dict(
        checkpoint["model_saturation_state_dict"]
    )

    logger.info(
        "Loaded best checkpoint from epoch %d",
        checkpoint["epoch"],
    )

    # =========================================================================
    # FINAL TEST
    # =========================================================================

    logger.info("")
    logger.info("=" * 80)
    logger.info("FINAL TEST")
    logger.info("=" * 80)

    test_metrics = evaluate(
        model_restoration=model_restoration,
        model_saturation=model_saturation,
        ssim_obj=ssim_metric,
        lpips_obj=lpips_model,
        dataloader=test_loader,
        device=device,
        split_name="test",
        epoch=checkpoint["epoch"],
        visualize=True,
    )

    logger.info("")
    logger.info("=" * 80)
    logger.info("FINAL RESULTS")
    logger.info("=" * 80)

    logger.info(
        "Best Epoch : %d",
        checkpoint["epoch"],
    )

    logger.info(
        "Val Loss   : %.6f",
        checkpoint["val_metrics"]["restoration_loss"],
    )

    logger.info(
        "Val MSE    : %.6f",
        checkpoint["val_metrics"]["mse"],
    )

    logger.info(
        "Val SSIM   : %.6f",
        checkpoint["val_metrics"]["ssim"],
    )

    logger.info(
        "Test Loss  : %.6f",
        test_metrics["restoration_loss"],
    )

    logger.info(
        "Test MSE   : %.6f",
        test_metrics["mse"],
    )

    logger.info(
        "Test SSIM  : %.6f",
        test_metrics["ssim"],
    )

    logger.info(
        "Test CHARB : %.6f",
        test_metrics["charb"],
    )

    logger.info(
        "Test EDGE  : %.6f",
        test_metrics["edge"],
    )

    logger.info(
        "Test HIST  : %.6f",
        test_metrics["hist"],
    )

    logger.info(
        "Test COLOUR: %.6f",
        test_metrics["colour"],
    )

    # =========================================================================
    # Save complete training history
    # =========================================================================

    history["test"] = test_metrics
    history["best_epoch"] = checkpoint["epoch"]
    history["best_val_loss_restoration"] = best_val_loss_restoration
    history["best_val_loss_saturation"] = best_val_loss_saturation

    with open(
        CHECKPOINT_DIR / "training_history.json",
        "w",
    ) as f:
        json.dump(
            history,
            f,
            indent=4,
        )

    logger.info(
        "Training history saved to %s",
        CHECKPOINT_DIR / "training_history.json",
    )

    logger.info(
        "Best checkpoint: %s",
        BEST_CHECKPOINT,
    )

    logger.info(
        "Test visualizations: %s",
        VISUALIZATION_DIR / "test",
    )

    return {
        "model_restoration": model_restoration,
        "model_saturation": model_saturation,
        "history": history,
        "test_metrics": test_metrics,
        "best_epoch": checkpoint["epoch"],
    }


if __name__ == "__main__":
    run()