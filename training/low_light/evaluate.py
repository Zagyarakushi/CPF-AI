import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchvision.utils import save_image

from models.low_light.illuwavemamba3 import IlluWaveMamba3
from training.low_light.preprocessor import LowLightDataset

# ==========================================================
# Configuration
# ==========================================================

CHECKPOINT_PATH = "checkpoints/low_light/" "best_illuwavemamba3.pth"

RESULTS_DIR = Path("evaluation_results/low_light")

SAVE_IMAGES = True

BATCH_SIZE = 4

NUM_WORKERS = 0

DATASET_SIZE = 100

IMAGE_SIZE = 256

MODEL_DIM = 64

NUM_MAMBA_BLOCKS = 2

SEED = 42

# Print progress every N images
PROGRESS_INTERVAL = 10


# ==========================================================
# Reproducibility
# ==========================================================


def set_seed(seed):
    """
    Make evaluation as deterministic as possible.
    """

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    # Deterministic CUDA operations.
    #
    # This can reduce performance slightly but is useful
    # when comparing experiments.

    if torch.cuda.is_available():

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed(SEED)


# ==========================================================
# Device
# ==========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


print("=" * 70)
print("Low-Light Model Evaluation")
print("=" * 70)

print(f"Device           : {device}")
print(f"Checkpoint       : {CHECKPOINT_PATH}")
print(f"Dataset size     : {DATASET_SIZE}")
print(f"Image size       : {IMAGE_SIZE}")
print(f"Model dimension  : {MODEL_DIM}")
print(f"Mamba blocks     : {NUM_MAMBA_BLOCKS}")
print(f"Random seed      : {SEED}")


# ==========================================================
# Result directories
# ==========================================================

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

IMAGE_RESULTS_DIR = RESULTS_DIR / "images"

if SAVE_IMAGES:

    IMAGE_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# ==========================================================
# Load model
# ==========================================================

print("\n" + "=" * 70)
print("Loading Model")
print("=" * 70)

model = IlluWaveMamba3(
    dim=MODEL_DIM,
    num_mamba_blocks=NUM_MAMBA_BLOCKS,
)


if not os.path.isfile(CHECKPOINT_PATH):

    raise FileNotFoundError(f"Checkpoint not found:\n" f"{CHECKPOINT_PATH}")


checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
)


# ==========================================================
# Extract state dictionary
# ==========================================================

if isinstance(checkpoint, dict):

    if "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    elif "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    else:

        # Assume this is already a state_dict.
        state_dict = checkpoint

else:

    state_dict = checkpoint


# ==========================================================
# Remove DataParallel prefix
# ==========================================================

clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith("module."):

        key = key[len("module.") :]

    clean_state_dict[key] = value


# ==========================================================
# Load weights
# ==========================================================

try:

    model.load_state_dict(
        clean_state_dict,
        strict=True,
    )

except RuntimeError as error:

    print("\nERROR: Checkpoint does not match model.")
    print(
        "Make sure MODEL_DIM and NUM_MAMBA_BLOCKS " "match the training configuration."
    )

    raise error


model.to(device)

model.eval()


print("Model loaded successfully.")


# ==========================================================
# Count parameters
# ==========================================================

total_parameters = sum(parameter.numel() for parameter in model.parameters())

trainable_parameters = sum(
    parameter.numel() for parameter in model.parameters() if parameter.requires_grad
)

print(f"Total parameters : " f"{total_parameters:,}")

print(f"Trainable params : " f"{trainable_parameters:,}")


# ==========================================================
# Dataset
# ==========================================================

print("\n" + "=" * 70)
print("Loading Evaluation Dataset")
print("=" * 70)


# ----------------------------------------------------------
# Temporary synthetic evaluation dataset
# ----------------------------------------------------------
#
# IMPORTANT:
#
# Your SyntheticLowLightDataset generates random data.
#
# For a proper experiment, use a fixed evaluation dataset.
#
# Later replace this with:
#
# from training.low_light.preprocessor import LowLightDataset
#
dataset = LowLightDataset(
    low_dir="dataset/Real_captured/Test/Low",
    normal_dir="dataset/Real_captured/Test/Normal",
    patch_size=None,
    augment=False,
    random_crop=False,
    full_resolution=True,
)
#
# ----------------------------------------------------------

# dataset = SyntheticLowLightDataset(
#     size=DATASET_SIZE,
#     image_size=IMAGE_SIZE,
#     augment=False,
# )

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda"),
)


print(f"Images available : " f"{len(dataset)}")


# ==========================================================
# Metric helper
# ==========================================================


def calculate_metrics(
    prediction,
    target,
):
    """
    Calculate image restoration metrics.

    prediction:
        Tensor of shape [1, C, H, W]

    target:
        Tensor of shape [1, C, H, W]
    """

    prediction = torch.clamp(
        prediction,
        0.0,
        1.0,
    )

    target = torch.clamp(
        target,
        0.0,
        1.0,
    )

    # ------------------------------------------------------
    # L1
    # ------------------------------------------------------

    l1 = torch.mean(torch.abs(prediction - target))

    # ------------------------------------------------------
    # PSNR
    # ------------------------------------------------------

    psnr = peak_signal_noise_ratio(
        prediction,
        target,
        data_range=1.0,
    )

    # ------------------------------------------------------
    # SSIM
    # ------------------------------------------------------

    ssim = structural_similarity_index_measure(
        prediction,
        target,
        data_range=1.0,
    )

    return (
        float(l1.item()),
        float(psnr.item()),
        float(ssim.item()),
    )


# ==========================================================
# Statistics helper
# ==========================================================


def calculate_statistics(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


# ==========================================================
# Metric storage
# ==========================================================

model_l1 = []
model_psnr = []
model_ssim = []

input_l1 = []
input_psnr = []
input_ssim = []

per_image_results = []


# ==========================================================
# Tensor statistics
# ==========================================================

input_means = []
output_means = []
target_means = []

input_stds = []
output_stds = []
target_stds = []


# ==========================================================
# Evaluation
# ==========================================================

print("\n" + "=" * 70)
print("Evaluating")
print("=" * 70)


image_index = 0


with torch.inference_mode():

    for batch_index, (
        low,
        high,
    ) in enumerate(loader):

        # --------------------------------------------------
        # Move tensors
        # --------------------------------------------------

        low = low.to(
            device,
            non_blocking=True,
        )

        high = high.to(
            device,
            non_blocking=True,
        )

        # --------------------------------------------------
        # Validate input
        # --------------------------------------------------

        if not torch.isfinite(low).all():

            raise RuntimeError("Input contains NaN or Inf values.")

        if not torch.isfinite(high).all():

            raise RuntimeError("Target contains NaN or Inf values.")

        # --------------------------------------------------
        # Validate dimensions
        # --------------------------------------------------

        if low.shape != high.shape:

            raise RuntimeError(
                "Input and target shapes do not match:\n"
                f"Input : {low.shape}\n"
                f"Target: {high.shape}"
            )

        # --------------------------------------------------
        # Forward pass
        # --------------------------------------------------

        output = model(low)

        # --------------------------------------------------
        # Validate model output
        # --------------------------------------------------

        if not torch.isfinite(output).all():

            raise RuntimeError("Model produced NaN or Inf values.")

        if output.shape != high.shape:

            raise RuntimeError(
                "Model output shape does not match target:\n"
                f"Output: {output.shape}\n"
                f"Target: {high.shape}"
            )

        # --------------------------------------------------
        # Clamp output
        # --------------------------------------------------

        output = torch.clamp(
            output,
            0.0,
            1.0,
        )

        # --------------------------------------------------
        # Evaluate each image independently
        # --------------------------------------------------

        for i in range(low.shape[0]):

            current_low = low[i : i + 1]

            current_output = output[i : i + 1]

            current_high = high[i : i + 1]

            # ==================================================
            # Model metrics
            # ==================================================

            (
                current_l1,
                current_psnr,
                current_ssim,
            ) = calculate_metrics(
                current_output,
                current_high,
            )

            # ==================================================
            # Input baseline
            # ==================================================

            (
                baseline_l1,
                baseline_psnr,
                baseline_ssim,
            ) = calculate_metrics(
                current_low,
                current_high,
            )

            # ==================================================
            # Store metrics
            # ==================================================

            model_l1.append(current_l1)

            model_psnr.append(current_psnr)

            model_ssim.append(current_ssim)

            input_l1.append(baseline_l1)

            input_psnr.append(baseline_psnr)

            input_ssim.append(baseline_ssim)

            # ==================================================
            # Tensor statistics
            # ==================================================

            input_means.append(current_low.mean().item())

            output_means.append(current_output.mean().item())

            target_means.append(current_high.mean().item())

            input_stds.append(current_low.std().item())

            output_stds.append(current_output.std().item())

            target_stds.append(current_high.std().item())

            # ==================================================
            # Improvements
            # ==================================================

            psnr_delta = current_psnr - baseline_psnr

            ssim_delta = current_ssim - baseline_ssim

            l1_delta = baseline_l1 - current_l1

            # ==================================================
            # Per-image result
            # ==================================================

            result = {
                "image": image_index,
                "model_l1": current_l1,
                "model_psnr": current_psnr,
                "model_ssim": current_ssim,
                "input_l1": baseline_l1,
                "input_psnr": baseline_psnr,
                "input_ssim": baseline_ssim,
                "l1_improvement": l1_delta,
                "psnr_improvement": psnr_delta,
                "ssim_improvement": ssim_delta,
                "input_mean": current_low.mean().item(),
                "output_mean": current_output.mean().item(),
                "target_mean": current_high.mean().item(),
                "input_std": current_low.std().item(),
                "output_std": current_output.std().item(),
                "target_std": current_high.std().item(),
            }

            per_image_results.append(result)

            # ==================================================
            # Save visual comparison
            # ==================================================

            if SAVE_IMAGES:

                #
                # [ LOW | OUTPUT | NORMAL ]
                #

                comparison = torch.cat(
                    [
                        current_low.cpu(),
                        current_output.cpu(),
                        current_high.cpu(),
                    ],
                    dim=3,
                )

                save_image(
                    comparison,
                    IMAGE_RESULTS_DIR / f"{image_index:05d}.png",
                )

            image_index += 1

        # --------------------------------------------------
        # Progress
        # --------------------------------------------------

        if image_index % PROGRESS_INTERVAL == 0 or image_index == len(dataset):

            print(f"Processed " f"{image_index:>5}/" f"{len(dataset)} images")


print()


# ==========================================================
# Calculate statistics
# ==========================================================

model_l1_stats = calculate_statistics(model_l1)

model_psnr_stats = calculate_statistics(model_psnr)

model_ssim_stats = calculate_statistics(model_ssim)

input_l1_stats = calculate_statistics(input_l1)

input_psnr_stats = calculate_statistics(input_psnr)

input_ssim_stats = calculate_statistics(input_ssim)


# ==========================================================
# Improvement statistics
# ==========================================================

l1_improvements = [result["l1_improvement"] for result in per_image_results]

psnr_improvements = [result["psnr_improvement"] for result in per_image_results]

ssim_improvements = [result["ssim_improvement"] for result in per_image_results]


l1_improvement_stats = calculate_statistics(l1_improvements)

psnr_improvement_stats = calculate_statistics(psnr_improvements)

ssim_improvement_stats = calculate_statistics(ssim_improvements)


# ==========================================================
# Percentage of images improved
# ==========================================================

num_images = len(per_image_results)


l1_improved_count = sum(value > 0 for value in l1_improvements)

psnr_improved_count = sum(value > 0 for value in psnr_improvements)

ssim_improved_count = sum(value > 0 for value in ssim_improvements)


l1_improved_percentage = 100.0 * l1_improved_count / num_images

psnr_improved_percentage = 100.0 * psnr_improved_count / num_images

ssim_improved_percentage = 100.0 * ssim_improved_count / num_images


# ==========================================================
# Tensor statistics
# ==========================================================

input_mean_stats = calculate_statistics(input_means)

output_mean_stats = calculate_statistics(output_means)

target_mean_stats = calculate_statistics(target_means)

input_std_stats = calculate_statistics(input_stds)

output_std_stats = calculate_statistics(output_stds)

target_std_stats = calculate_statistics(target_stds)


# ==========================================================
# Print results
# ==========================================================

print("=" * 70)
print("EVALUATION RESULTS")
print("=" * 70)

print(f"Images evaluated : {num_images}")


# ==========================================================
# Model results
# ==========================================================

print("\nMODEL")
print("-" * 70)

print(
    f"L1 Loss\n"
    f"  Mean   : {model_l1_stats['mean']:.6f}\n"
    f"  Median : {model_l1_stats['median']:.6f}\n"
    f"  Std    : {model_l1_stats['std']:.6f}\n"
    f"  Min    : {model_l1_stats['min']:.6f}\n"
    f"  Max    : {model_l1_stats['max']:.6f}"
)

print(
    f"\nPSNR\n"
    f"  Mean   : {model_psnr_stats['mean']:.4f} dB\n"
    f"  Median : {model_psnr_stats['median']:.4f} dB\n"
    f"  Std    : {model_psnr_stats['std']:.4f} dB\n"
    f"  Min    : {model_psnr_stats['min']:.4f} dB\n"
    f"  Max    : {model_psnr_stats['max']:.4f} dB"
)

print(
    f"\nSSIM\n"
    f"  Mean   : {model_ssim_stats['mean']:.4f}\n"
    f"  Median : {model_ssim_stats['median']:.4f}\n"
    f"  Std    : {model_ssim_stats['std']:.4f}\n"
    f"  Min    : {model_ssim_stats['min']:.4f}\n"
    f"  Max    : {model_ssim_stats['max']:.4f}"
)


# ==========================================================
# Baseline
# ==========================================================

print("\nLOW-LIGHT INPUT BASELINE")
print("-" * 70)

print(f"L1 Loss : " f"{input_l1_stats['mean']:.6f}")

print(f"PSNR    : " f"{input_psnr_stats['mean']:.4f} dB")

print(f"SSIM    : " f"{input_ssim_stats['mean']:.4f}")


# ==========================================================
# Improvement
# ==========================================================

print("\nIMPROVEMENT OVER INPUT")
print("-" * 70)

print(
    f"L1 improvement\n"
    f"  Mean : "
    f"{l1_improvement_stats['mean']:+.6f}\n"
    f"  Improved images : "
    f"{l1_improved_count}/{num_images} "
    f"({l1_improved_percentage:.2f}%)"
)

print(
    f"\nPSNR improvement\n"
    f"  Mean : "
    f"{psnr_improvement_stats['mean']:+.4f} dB\n"
    f"  Improved images : "
    f"{psnr_improved_count}/{num_images} "
    f"({psnr_improved_percentage:.2f}%)"
)

print(
    f"\nSSIM improvement\n"
    f"  Mean : "
    f"{ssim_improvement_stats['mean']:+.4f}\n"
    f"  Improved images : "
    f"{ssim_improved_count}/{num_images} "
    f"({ssim_improved_percentage:.2f}%)"
)


# ==========================================================
# Output distribution
# ==========================================================

print("\nOUTPUT DISTRIBUTION")
print("-" * 70)

print(f"Input mean intensity\n" f"  Mean : {input_mean_stats['mean']:.6f}")

print(f"Output mean intensity\n" f"  Mean : {output_mean_stats['mean']:.6f}")

print(f"Target mean intensity\n" f"  Mean : {target_mean_stats['mean']:.6f}")

print(f"\nInput standard deviation\n" f"  Mean : {input_std_stats['mean']:.6f}")

print(f"Output standard deviation\n" f"  Mean : {output_std_stats['mean']:.6f}")

print(f"Target standard deviation\n" f"  Mean : {target_std_stats['mean']:.6f}")


# ==========================================================
# Best / worst
# ==========================================================

best_psnr = sorted(
    per_image_results,
    key=lambda x: x["model_psnr"],
    reverse=True,
)[:10]


worst_psnr = sorted(
    per_image_results,
    key=lambda x: x["model_psnr"],
)[:10]


best_ssim = sorted(
    per_image_results,
    key=lambda x: x["model_ssim"],
    reverse=True,
)[:10]


print("\nBEST 10 IMAGES BY PSNR")
print("-" * 70)

for result in best_psnr:

    print(
        f"Image {result['image']:05d} | "
        f"PSNR {result['model_psnr']:.4f} dB | "
        f"SSIM {result['model_ssim']:.4f} | "
        f"ΔPSNR {result['psnr_improvement']:+.4f}"
    )


print("\nWORST 10 IMAGES BY PSNR")
print("-" * 70)

for result in worst_psnr:

    print(
        f"Image {result['image']:05d} | "
        f"PSNR {result['model_psnr']:.4f} dB | "
        f"SSIM {result['model_ssim']:.4f} | "
        f"ΔPSNR {result['psnr_improvement']:+.4f}"
    )


print("\nBEST 10 IMAGES BY SSIM")
print("-" * 70)

for result in best_ssim:

    print(
        f"Image {result['image']:05d} | "
        f"SSIM {result['model_ssim']:.4f} | "
        f"PSNR {result['model_psnr']:.4f} dB | "
        f"ΔSSIM {result['ssim_improvement']:+.4f}"
    )


# ==========================================================
# Save per-image CSV
# ==========================================================

csv_path = RESULTS_DIR / "per_image_results.csv"


with open(
    csv_path,
    "w",
    newline="",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image",
            "model_l1",
            "model_psnr",
            "model_ssim",
            "input_l1",
            "input_psnr",
            "input_ssim",
            "l1_improvement",
            "psnr_improvement",
            "ssim_improvement",
            "input_mean",
            "output_mean",
            "target_mean",
            "input_std",
            "output_std",
            "target_std",
        ],
    )

    writer.writeheader()

    writer.writerows(per_image_results)


# ==========================================================
# Save summary JSON
# ==========================================================

summary = {
    "configuration": {
        "checkpoint": CHECKPOINT_PATH,
        "dataset_size": DATASET_SIZE,
        "image_size": IMAGE_SIZE,
        "model_dim": MODEL_DIM,
        "num_mamba_blocks": NUM_MAMBA_BLOCKS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "device": str(device),
    },
    "num_images": num_images,
    "model": {
        "l1": model_l1_stats,
        "psnr": model_psnr_stats,
        "ssim": model_ssim_stats,
    },
    "input_baseline": {
        "l1": input_l1_stats,
        "psnr": input_psnr_stats,
        "ssim": input_ssim_stats,
    },
    "improvement": {
        "l1": l1_improvement_stats,
        "psnr": psnr_improvement_stats,
        "ssim": ssim_improvement_stats,
    },
    "percentage_improved": {
        "l1": l1_improved_percentage,
        "psnr": psnr_improved_percentage,
        "ssim": ssim_improved_percentage,
    },
    "output_distribution": {
        "input_mean": input_mean_stats,
        "output_mean": output_mean_stats,
        "target_mean": target_mean_stats,
        "input_std": input_std_stats,
        "output_std": output_std_stats,
        "target_std": target_std_stats,
    },
}


json_path = RESULTS_DIR / "evaluation_summary.json"


with open(
    json_path,
    "w",
) as file:

    json.dump(
        summary,
        file,
        indent=4,
    )


# ==========================================================
# Final
# ==========================================================

print("\n" + "=" * 70)
print("Evaluation Complete")
print("=" * 70)

print(f"Per-image CSV : {csv_path}")

print(f"Summary JSON  : {json_path}")

if SAVE_IMAGES:

    print(f"Images        : " f"{IMAGE_RESULTS_DIR}")

print("=" * 70)
