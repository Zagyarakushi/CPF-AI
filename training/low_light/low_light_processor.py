
"""
The script:
    1. Discovers Low/GT images.
    2. Creates matched image pairs.
    3. Validates that every pair has both images.
    4. Analyzes image dimensions, channels, mode, aspect ratio,
       file size, etc.
    5. Produces statistical summaries.
    6. Produces resolution-frequency tables.
    7. Splits TRAIN pairs into train/validation pair-wise.
    8. Leaves the official TEST set untouched.
    9. Writes CSV manifests.
   10. Optionally creates symlink-based train/val/test directories.
   11. Writes a JSON summary.
"""

from __future__ import annotations
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

PROJECT_DIR = Path.cwd()
DATASET_DIR = PROJECT_DIR / "LOLv2"
OUTPUT_DIR = PROJECT_DIR / "LOLv2_processed"
TRAIN_RATIO = 0.80
VAL_RATIO = 1.0 - TRAIN_RATIO
RANDOM_SEED = 42
CREATE_SYMLINKS = True

# If CREATE_SYMLINKS = True:
# False -> symlinks, no image duplication
# True  -> physically copy the images
COPY_FILES = False
# If True, delete OUTPUT_DIR before starting
OVERWRITE_OUTPUT = False

# Supported image formats
SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# ============================================================
# Utility functions
# ============================================================

def find_image_files(directory: Path) -> Dict[str, Path]:
    """
    Find images recursively and index them by filename stem.

    Example:
        00001.png -> key "00001"
    """

    if not directory.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {directory}"
        )

    files = {}

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        key = path.stem

        if key in files:
            raise RuntimeError(
                f"Duplicate image stem found in {directory}: "
                f"{key}\n"
                f"Files:\n"
                f"  {files[key]}\n"
                f"  {path}"
            )

        files[key] = path

    return files


def relative_path(path: Path, root: Path) -> str:
    """
    Return a POSIX-style path relative to root.
    """
    return path.relative_to(root).as_posix()


def get_channels(image: Image.Image) -> int:
    """
    Determine number of channels from PIL image mode.
    """

    mode = image.mode

    channel_map = {
        "1": 1,
        "L": 1,
        "P": 1,
        "LA": 2,
        "RGB": 3,
        "RGBA": 4,
        "CMYK": 4,
        "YCbCr": 3,
        "LAB": 3,
        "HSV": 3,
        "I": 1,
        "F": 1,
    }

    if mode in channel_map:
        return channel_map[mode]

    # Fallback using getbands()
    return len(image.getbands())


# ============================================================
# Pair discovery
# ============================================================

def create_pairs(
    low_dir: Path,
    gt_dir: Path,
    dataset_root: Path,
    split_name: str,
) -> Tuple[List[dict], List[str], List[str]]:
    """
    Match Low and GT images by filename stem.

    Returns:
        pairs
        missing_low
        missing_gt
    """

    print(f"\n{'=' * 70}")
    print(f"Discovering {split_name.upper()} pairs")
    print(f"{'=' * 70}")

    low_files = find_image_files(low_dir)
    gt_files = find_image_files(gt_dir)

    low_keys = set(low_files)
    gt_keys = set(gt_files)

    missing_low = sorted(gt_keys - low_keys)
    missing_gt = sorted(low_keys - gt_keys)

    common_keys = sorted(low_keys & gt_keys)

    print(f"Low images : {len(low_files)}")
    print(f"GT images  : {len(gt_files)}")
    print(f"Pairs      : {len(common_keys)}")
    print(f"Missing Low: {len(missing_low)}")
    print(f"Missing GT : {len(missing_gt)}")

    pairs = []

    for pair_id in common_keys:
        low_path = low_files[pair_id]
        gt_path = gt_files[pair_id]

        pairs.append(
            {
                "pair_id": pair_id,
                "split": split_name,
                "input_path": relative_path(low_path, dataset_root),
                "gt_path": relative_path(gt_path, dataset_root),
                "_input_path": low_path,
                "_gt_path": gt_path,
            }
        )

    return pairs, missing_low, missing_gt


# ============================================================
# Image analysis
# ============================================================

def analyse_single_image(
    path: Path,
) -> dict:
    """
    Extract metadata from one image.
    """

    file_size_bytes = path.stat().st_size

    try:
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            channels = get_channels(image)

            if height > 0:
                aspect_ratio = width / height
            else:
                aspect_ratio = np.nan

            return {
                "width": width,
                "height": height,
                "channels": channels,
                "mode": mode,
                "aspect_ratio": aspect_ratio,
                "file_size_bytes": file_size_bytes,
                "file_size_kb": file_size_bytes / 1024.0,
                "file_size_mb": file_size_bytes / (1024.0 ** 2),
                "valid": True,
                "error": "",
            }

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "width": np.nan,
            "height": np.nan,
            "channels": np.nan,
            "mode": "",
            "aspect_ratio": np.nan,
            "file_size_bytes": file_size_bytes,
            "file_size_kb": file_size_bytes / 1024.0,
            "file_size_mb": file_size_bytes / (1024.0 ** 2),
            "valid": False,
            "error": str(exc),
        }


def analyse_pairs(
    pairs: List[dict],
    dataset_root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analyse both input and GT images.

    Returns:
        pair_dataframe
        image_dataframe
    """

    print(f"\n{'=' * 70}")
    print("Analysing images")
    print(f"{'=' * 70}")

    pair_rows = []
    image_rows = []

    total = len(pairs)

    for index, pair in enumerate(pairs, start=1):

        input_path = pair["_input_path"]
        gt_path = pair["_gt_path"]

        input_info = analyse_single_image(input_path)
        gt_info = analyse_single_image(gt_path)

        # ----------------------------------------------------
        # Pair-level information
        # ----------------------------------------------------

        input_size = None
        gt_size = None

        if input_info["valid"]:
            input_size = (
                int(input_info["width"]),
                int(input_info["height"]),
            )

        if gt_info["valid"]:
            gt_size = (
                int(gt_info["width"]),
                int(gt_info["height"]),
            )

        pair_rows.append(
            {
                "pair_id": pair["pair_id"],
                "split": pair["split"],
                "input_path": pair["input_path"],
                "gt_path": pair["gt_path"],

                "input_width": input_info["width"],
                "input_height": input_info["height"],
                "input_channels": input_info["channels"],
                "input_mode": input_info["mode"],
                "input_aspect_ratio": input_info["aspect_ratio"],
                "input_file_size_mb": input_info["file_size_mb"],
                "input_valid": input_info["valid"],
                "input_error": input_info["error"],

                "gt_width": gt_info["width"],
                "gt_height": gt_info["height"],
                "gt_channels": gt_info["channels"],
                "gt_mode": gt_info["mode"],
                "gt_aspect_ratio": gt_info["aspect_ratio"],
                "gt_file_size_mb": gt_info["file_size_mb"],
                "gt_valid": gt_info["valid"],
                "gt_error": gt_info["error"],

                "same_dimensions": (
                    input_size is not None
                    and gt_size is not None
                    and input_size == gt_size
                ),
            }
        )

        # ----------------------------------------------------
        # Individual-image rows
        # ----------------------------------------------------

        image_rows.append(
            {
                "pair_id": pair["pair_id"],
                "split": pair["split"],
                "role": "input",
                "path": pair["input_path"],
                **input_info,
            }
        )

        image_rows.append(
            {
                "pair_id": pair["pair_id"],
                "split": pair["split"],
                "role": "gt",
                "path": pair["gt_path"],
                **gt_info,
            }
        )

        if index % 50 == 0 or index == total:
            print(
                f"Processed {index:4d}/{total} pairs",
                end="\r",
            )

    print()

    pair_df = pd.DataFrame(pair_rows)
    image_df = pd.DataFrame(image_rows)

    return pair_df, image_df


# ============================================================
# Statistical summaries
# ============================================================

def numerical_summary(
    df: pd.DataFrame,
    columns: List[str],
) -> pd.DataFrame:
    """
    Generate descriptive statistics including percentiles.
    """

    rows = []

    for column in columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce",
        ).dropna()

        if len(values) == 0:
            continue

        rows.append(
            {
                "metric": column,
                "count": int(values.count()),
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "std": float(values.std()),
                "p01": float(values.quantile(0.01)),
                "p05": float(values.quantile(0.05)),
                "p10": float(values.quantile(0.10)),
                "p25": float(values.quantile(0.25)),
                "p50": float(values.quantile(0.50)),
                "p75": float(values.quantile(0.75)),
                "p90": float(values.quantile(0.90)),
                "p95": float(values.quantile(0.95)),
                "p99": float(values.quantile(0.99)),
            }
        )

    return pd.DataFrame(rows)


def categorical_summary(
    df: pd.DataFrame,
    column: str,
) -> pd.DataFrame:
    """
    Frequency table for categorical columns.
    """

    counts = (
        df[column]
        .value_counts(dropna=False)
        .rename_axis(column)
        .reset_index(name="count")
    )

    counts["percentage"] = (
        counts["count"] / len(df) * 100.0
    )

    return counts


def resolution_summary(
    df: pd.DataFrame,
    role: str,
) -> pd.DataFrame:
    """
    Count unique image resolutions.
    """

    width_col = f"{role}_width"
    height_col = f"{role}_height"

    temp = df[
        [width_col, height_col]
    ].dropna()

    temp = temp.copy()

    temp["width"] = temp[width_col].astype(int)
    temp["height"] = temp[height_col].astype(int)

    result = (
        temp.groupby(["width", "height"])
        .size()
        .reset_index(name="count")
        .sort_values(
            ["count", "height", "width"],
            ascending=[False, False, False],
        )
    )

    result["percentage"] = (
        result["count"] / len(temp) * 100.0
    )

    return result


# ============================================================
# Pair validation
# ============================================================

def validate_pairs(pair_df: pd.DataFrame):
    """
    Validate that input and GT dimensions match.
    """

    print(f"\n{'=' * 70}")
    print("Pair validation")
    print(f"{'=' * 70}")

    total = len(pair_df)

    valid_input = int(pair_df["input_valid"].sum())
    valid_gt = int(pair_df["gt_valid"].sum())
    same_dimensions = int(
        pair_df["same_dimensions"].sum()
    )

    print(f"Total pairs             : {total}")
    print(f"Valid input images      : {valid_input}")
    print(f"Valid GT images         : {valid_gt}")
    print(f"Same input/GT dimensions: {same_dimensions}")

    if total > 0:
        print(
            f"Dimension match rate    : "
            f"{same_dimensions / total * 100:.2f}%"
        )

    dimension_mismatch = pair_df[
        ~pair_df["same_dimensions"]
    ]

    if len(dimension_mismatch) > 0:

        print(
            f"\nWARNING: {len(dimension_mismatch)} "
            "pairs have different dimensions."
        )

        print(
            dimension_mismatch[
                [
                    "pair_id",
                    "input_width",
                    "input_height",
                    "gt_width",
                    "gt_height",
                ]
            ].head(20).to_string(index=False)
        )

    invalid = pair_df[
        (~pair_df["input_valid"])
        | (~pair_df["gt_valid"])
    ]

    if len(invalid) > 0:

        print(
            f"\nWARNING: {len(invalid)} pairs contain "
            "invalid images."
        )

        print(
            invalid[
                [
                    "pair_id",
                    "input_error",
                    "gt_error",
                ]
            ].head(20).to_string(index=False)
        )


# ============================================================
# Pair-wise train/validation split
# ============================================================

def split_train_validation(
    train_pairs: List[dict],
    train_ratio: float,
    seed: int,
) -> Tuple[List[dict], List[dict]]:
    """
    Split complete image pairs.

    IMPORTANT:
        Low and GT never get separated.
    """

    if not 0.0 < train_ratio < 1.0:
        raise ValueError(
            "TRAIN_RATIO must be greater than 0 "
            "and less than 1."
        )

    pairs = list(train_pairs)

    rng = random.Random(seed)
    rng.shuffle(pairs)

    n_total = len(pairs)

    n_train = int(round(n_total * train_ratio))

    # Ensure both sets contain something.
    n_train = max(1, min(n_total - 1, n_train))

    train_split = pairs[:n_train]
    val_split = pairs[n_train:]

    return train_split, val_split


# ============================================================
# CSV writing
# ============================================================

def write_manifest(
    pairs: List[dict],
    output_file: Path,
):
    """
    Write a simple pair manifest.

    CSV format:

        pair_id,input_path,gt_path
    """

    rows = []

    for pair in pairs:
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "input_path": pair["input_path"],
                "gt_path": pair["gt_path"],
            }
        )

    df = pd.DataFrame(rows)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_file,
        index=False,
    )


# ============================================================
# Symlink/copy dataset creation
# ============================================================

def create_dataset_structure(
    split_name: str,
    pairs: List[dict],
    dataset_root: Path,
    output_root: Path,
    copy_files: bool = False,
):
    """
    Create:

        output/
        └── split/
            ├── Low/
            └── GT/

    using symlinks by default.
    """

    split_root = output_root / split_name

    low_output = split_root / "Low"
    gt_output = split_root / "GT"

    low_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    gt_output.mkdir(
        parents=True,
        exist_ok=True,
    )

    for pair in pairs:

        input_source = dataset_root / pair["input_path"]
        gt_source = dataset_root / pair["gt_path"]

        input_destination = (
            low_output / input_source.name
        )

        gt_destination = (
            gt_output / gt_source.name
        )

        if copy_files:

            shutil.copy2(
                input_source,
                input_destination,
            )

            shutil.copy2(
                gt_source,
                gt_destination,
            )

        else:

            # Use absolute source paths.
            input_source_abs = input_source.resolve()
            gt_source_abs = gt_source.resolve()

            if not input_destination.exists():
                input_destination.symlink_to(
                    input_source_abs
                )

            if not gt_destination.exists():
                gt_destination.symlink_to(
                    gt_source_abs
                )


# ============================================================
# JSON summary
# ============================================================

def dataframe_basic_stats(
    df: pd.DataFrame,
) -> dict:
    """
    Convert basic dataframe information to JSON-safe dict.
    """

    if len(df) == 0:
        return {}

    result = {
        "count": int(len(df)),
    }

    return result


def build_json_summary(
    pair_df: pd.DataFrame,
    image_df: pd.DataFrame,
    train_pairs: List[dict],
    val_pairs: List[dict],
    test_pairs: List[dict],
    train_ratio: float,
    seed: int,
) -> dict:

    summary = {
        "dataset": "LOLv2 Real",
        "seed": seed,
        "train_ratio": train_ratio,
        "validation_ratio": 1.0 - train_ratio,

        "pair_counts": {
            "original_train": len(train_pairs) + len(val_pairs),
            "train": len(train_pairs),
            "validation": len(val_pairs),
            "test": len(test_pairs),
            "all": (
                len(train_pairs)
                + len(val_pairs)
                + len(test_pairs)
            ),
        },

        "image_counts": {
            "train": len(train_pairs) * 2,
            "validation": len(val_pairs) * 2,
            "test": len(test_pairs) * 2,
            "all": len(image_df),
        },

        "pair_validation": {
            "input_valid": int(
                pair_df["input_valid"].sum()
            ),
            "gt_valid": int(
                pair_df["gt_valid"].sum()
            ),
            "same_dimensions": int(
                pair_df["same_dimensions"].sum()
            ),
            "dimension_mismatches": int(
                (~pair_df["same_dimensions"]).sum()
            ),
        },
    }

    # --------------------------------------------------------
    # Image statistics by role
    # --------------------------------------------------------

    for role in ["input", "gt"]:

        role_df = image_df[
            image_df["role"] == role
        ]

        numerical_columns = [
            "width",
            "height",
            "channels",
            "aspect_ratio",
            "file_size_kb",
            "file_size_mb",
        ]

        role_stats = {}

        for column in numerical_columns:

            values = pd.to_numeric(
                role_df[column],
                errors="coerce",
            ).dropna()

            if len(values) == 0:
                continue

            role_stats[column] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "std": float(values.std()),
                "p01": float(values.quantile(0.01)),
                "p05": float(values.quantile(0.05)),
                "p25": float(values.quantile(0.25)),
                "p50": float(values.quantile(0.50)),
                "p75": float(values.quantile(0.75)),
                "p95": float(values.quantile(0.95)),
                "p99": float(values.quantile(0.99)),
            }

        role_stats["modes"] = (
            role_df["mode"]
            .value_counts()
            .to_dict()
        )

        role_stats["channels"] = (
            role_df["channels"]
            .value_counts()
            .to_dict()
        )

        summary[f"{role}_statistics"] = role_stats

    return summary


# ============================================================
# Pretty printing
# ============================================================

def print_dataset_summary(
    pair_df: pd.DataFrame,
    image_df: pd.DataFrame,
    train_pairs: List[dict],
    val_pairs: List[dict],
    test_pairs: List[dict],
):
    """
    Print useful dataset statistics to terminal.
    """

    print("\n")
    print("=" * 80)
    print("LOLv2 REAL DATASET SUMMARY")
    print("=" * 80)

    print("\nPAIR COUNTS")
    print("-" * 80)

    print(
        f"Original training pairs : "
        f"{len(train_pairs) + len(val_pairs)}"
    )

    print(
        f"Training pairs           : "
        f"{len(train_pairs)}"
    )

    print(
        f"Validation pairs        : "
        f"{len(val_pairs)}"
    )

    print(
        f"Test pairs              : "
        f"{len(test_pairs)}"
    )

    print(
        f"Total pairs             : "
        f"{len(train_pairs) + len(val_pairs) + len(test_pairs)}"
    )

    print("\nIMAGE COUNTS")
    print("-" * 80)

    print(
        f"Training images          : "
        f"{len(train_pairs) * 2}"
    )

    print(
        f"Validation images        : "
        f"{len(val_pairs) * 2}"
    )

    print(
        f"Test images              : "
        f"{len(test_pairs) * 2}"
    )

    print(
        f"Total images             : "
        f"{len(image_df)}"
    )

    # --------------------------------------------------------
    # Per-role statistics
    # --------------------------------------------------------

    for role in ["input", "gt"]:

        role_df = image_df[
            image_df["role"] == role
        ]

        print("\n")
        print("=" * 80)
        print(
            f"{role.upper()} IMAGE STATISTICS"
        )
        print("=" * 80)

        numerical = [
            "width",
            "height",
            "channels",
            "aspect_ratio",
            "file_size_mb",
        ]

        stats = numerical_summary(
            role_df,
            numerical,
        )

        if len(stats) > 0:
            display_columns = [
                "metric",
                "count",
                "min",
                "max",
                "mean",
                "median",
                "std",
                "p25",
                "p75",
            ]

            print(
                stats[
                    display_columns
                ].to_string(index=False)
            )

        print("\nModes:")
        print(
            role_df["mode"]
            .value_counts()
            .to_string()
        )

        print("\nChannels:")
        print(
            role_df["channels"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        # ----------------------------------------------------
        # Resolution summary
        # ----------------------------------------------------

        resolutions = resolution_summary(
            pair_df,
            role,
        )

        print("\nMost common resolutions:")

        print(
            resolutions.head(15)
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # Pair dimension consistency
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("PAIR DIMENSION CONSISTENCY")
    print("=" * 80)

    total = len(pair_df)

    if total > 0:

        same = int(
            pair_df["same_dimensions"].sum()
        )

        different = total - same

        print(
            f"Same dimensions : "
            f"{same}/{total} "
            f"({same / total * 100:.2f}%)"
        )

        print(
            f"Different       : "
            f"{different}/{total} "
            f"({different / total * 100:.2f}%)"
        )


def main():

    dataset_root = DATASET_DIR.resolve()
    output_root = OUTPUT_DIR.resolve()

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist:\n"
            f"{dataset_root}\n\n"
            f"Expected the LOLv2 dataset at:\n"
            f"{PROJECT_DIR / 'LOLv2'}"
        )

    if not dataset_root.is_dir():
        raise NotADirectoryError(
            f"Dataset path is not a directory:\n"
            f"{dataset_root}"
        )

    if not 0.0 < TRAIN_RATIO < 1.0:
        raise ValueError(
            "TRAIN_RATIO must be greater than 0 and less than 1."
        )

    if abs((TRAIN_RATIO + VAL_RATIO) - 1.0) > 1e-9:
        raise ValueError(
            "TRAIN_RATIO + VAL_RATIO must equal 1.0."
        )

    if COPY_FILES and not CREATE_SYMLINKS:
        raise ValueError(
            "COPY_FILES=True requires CREATE_SYMLINKS=True."
        )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    if output_root.exists() and OVERWRITE_OUTPUT:

        print(
            f"Removing existing output directory:\n"
            f"{output_root}"
        )

        shutil.rmtree(output_root)

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata_root = output_root / "metadata"

    metadata_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Set random seeds
    # --------------------------------------------------------

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("=" * 80)
    print("LOLv2 REAL ANALYSIS")
    print("=" * 80)

    print(f"\nDataset           : {dataset_root}")
    print(f"Output            : {output_root}")
    print(f"Train ratio       : {TRAIN_RATIO:.2%}")
    print(f"Validation ratio  : {VAL_RATIO:.2%}")
    print(f"Random seed       : {RANDOM_SEED}")
    print(f"Create structure  : {CREATE_SYMLINKS}")
    print(f"Copy files        : {COPY_FILES}")
    print(f"Overwrite output  : {OVERWRITE_OUTPUT}")

    # --------------------------------------------------------
    # Locate dataset directories
    # --------------------------------------------------------

    train_low = dataset_root / "Train" / "Input"
    train_gt = dataset_root / "Train" / "GT"

    test_low = dataset_root / "Test" / "Input"
    test_gt = dataset_root / "Test" / "GT"

    required_dirs = [
        train_low,
        train_gt,
        test_low,
        test_gt,
    ]

    print("\nChecking dataset structure...")

    for directory in required_dirs:

        if not directory.exists():
            raise FileNotFoundError(
                f"Required directory not found:\n"
                f"{directory}\n\n"
                f"Expected structure:\n"
                f"LOLv2/\n"
                f"├── Train/\n"
                f"│   ├── Low/\n"
                f"│   └── GT/\n"
                f"└── Test/\n"
                f"    ├── Low/\n"
                f"    └── GT/"
            )

        if not directory.is_dir():
            raise NotADirectoryError(
                f"Expected a directory but found:\n"
                f"{directory}"
            )

        print(f"OK: {directory}")

    # --------------------------------------------------------
    # Discover original training pairs
    # --------------------------------------------------------

    (
        train_pairs_original,
        train_missing_low,
        train_missing_gt,
    ) = create_pairs(
        train_low,
        train_gt,
        dataset_root,
        "train_original",
    )

    # --------------------------------------------------------
    # Discover official test pairs
    # --------------------------------------------------------

    (
        test_pairs,
        test_missing_low,
        test_missing_gt,
    ) = create_pairs(
        test_low,
        test_gt,
        dataset_root,
        "test",
    )

    # --------------------------------------------------------
    # Report unmatched files
    # --------------------------------------------------------

    unmatched = (
        train_missing_low
        + train_missing_gt
        + test_missing_low
        + test_missing_gt
    )

    if unmatched:

        print("\nWARNING: Unmatched files were found.")

        if train_missing_low:
            print(
                "\nTraining images missing from Low:"
            )
            print(train_missing_low)

        if train_missing_gt:
            print(
                "\nTraining images missing from GT:"
            )
            print(train_missing_gt)

        if test_missing_low:
            print(
                "\nTest images missing from Low:"
            )
            print(test_missing_low)

        if test_missing_gt:
            print(
                "\nTest images missing from GT:"
            )
            print(test_missing_gt)

    # --------------------------------------------------------
    # Pair-wise train / validation split
    # --------------------------------------------------------

    train_pairs, val_pairs = split_train_validation(
        train_pairs_original,
        TRAIN_RATIO,
        RANDOM_SEED,
    )

    # --------------------------------------------------------
    # Update split names
    # --------------------------------------------------------

    for pair in train_pairs:
        pair["split"] = "train"

    for pair in val_pairs:
        pair["split"] = "val"

    for pair in test_pairs:
        pair["split"] = "test"

    # --------------------------------------------------------
    # Combine all pairs
    # --------------------------------------------------------

    all_pairs = (
        train_pairs
        + val_pairs
        + test_pairs
    )

    # --------------------------------------------------------
    # Analyse all images
    # --------------------------------------------------------

    pair_df, image_df = analyse_pairs(
        all_pairs,
        dataset_root,
    )

    # --------------------------------------------------------
    # Validate pairs
    # --------------------------------------------------------

    validate_pairs(pair_df)

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print_dataset_summary(
        pair_df,
        image_df,
        train_pairs,
        val_pairs,
        test_pairs,
    )

    # ========================================================
    # Write manifests
    # ========================================================

    print("\n")
    print("=" * 80)
    print("WRITING MANIFESTS")
    print("=" * 80)

    train_manifest = metadata_root / "train.csv"
    val_manifest = metadata_root / "val.csv"
    test_manifest = metadata_root / "test.csv"
    all_manifest = metadata_root / "all_pairs.csv"

    write_manifest(
        train_pairs,
        train_manifest,
    )

    write_manifest(
        val_pairs,
        val_manifest,
    )

    write_manifest(
        test_pairs,
        test_manifest,
    )

    write_manifest(
        all_pairs,
        all_manifest,
    )

    print(f"Written: {train_manifest}")
    print(f"Written: {val_manifest}")
    print(f"Written: {test_manifest}")
    print(f"Written: {all_manifest}")

    # --------------------------------------------------------
    # Write detailed pair analysis
    # --------------------------------------------------------

    pair_analysis_file = (
        metadata_root / "pair_analysis.csv"
    )

    pair_df.to_csv(
        pair_analysis_file,
        index=False,
    )

    print(
        f"Written: {pair_analysis_file}"
    )

    # --------------------------------------------------------
    # Write image analysis
    # --------------------------------------------------------

    image_analysis_file = (
        metadata_root / "image_analysis.csv"
    )

    image_df.to_csv(
        image_analysis_file,
        index=False,
    )

    print(
        f"Written: {image_analysis_file}"
    )

    # ========================================================
    # Statistical tables
    # ========================================================

    print("\nWriting statistical summaries...")

    for role in ["input", "gt"]:

        role_df = image_df[
            image_df["role"] == role
        ]

        # ----------------------------------------------------
        # Numerical statistics
        # ----------------------------------------------------

        numerical_file = (
            metadata_root
            / f"{role}_numerical_statistics.csv"
        )

        numerical_stats = numerical_summary(
            role_df,
            [
                "width",
                "height",
                "channels",
                "aspect_ratio",
                "file_size_bytes",
                "file_size_kb",
                "file_size_mb",
            ],
        )

        numerical_stats.to_csv(
            numerical_file,
            index=False,
        )

        # ----------------------------------------------------
        # Mode distribution
        # ----------------------------------------------------

        mode_file = (
            metadata_root
            / f"{role}_mode_distribution.csv"
        )

        categorical_summary(
            role_df,
            "mode",
        ).to_csv(
            mode_file,
            index=False,
        )

        # ----------------------------------------------------
        # Channel distribution
        # ----------------------------------------------------

        channel_file = (
            metadata_root
            / f"{role}_channel_distribution.csv"
        )

        categorical_summary(
            role_df,
            "channels",
        ).to_csv(
            channel_file,
            index=False,
        )

        # ----------------------------------------------------
        # Resolution distribution
        # ----------------------------------------------------

        resolution_file = (
            metadata_root
            / f"{role}_resolution_distribution.csv"
        )

        resolution_summary(
            pair_df,
            role,
        ).to_csv(
            resolution_file,
            index=False,
        )

        print(
            f"Written statistics for {role}"
        )

    # ========================================================
    # Split-specific statistics
    # ========================================================

    split_stats = []

    for split_name in [
        "train",
        "val",
        "test",
    ]:

        split_df = image_df[
            image_df["split"] == split_name
        ]

        for role in ["input", "gt"]:

            role_df = split_df[
                split_df["role"] == role
            ]

            if len(role_df) == 0:
                continue

            split_stats.append(
                {
                    "split": split_name,
                    "role": role,
                    "images": len(role_df),

                    "width_min": role_df[
                        "width"
                    ].min(),

                    "width_max": role_df[
                        "width"
                    ].max(),

                    "width_mean": role_df[
                        "width"
                    ].mean(),

                    "width_median": role_df[
                        "width"
                    ].median(),

                    "height_min": role_df[
                        "height"
                    ].min(),

                    "height_max": role_df[
                        "height"
                    ].max(),

                    "height_mean": role_df[
                        "height"
                    ].mean(),

                    "height_median": role_df[
                        "height"
                    ].median(),

                    "channels": (
                        role_df["channels"]
                        .value_counts()
                        .to_dict()
                    ),

                    "modes": (
                        role_df["mode"]
                        .value_counts()
                        .to_dict()
                    ),
                }
            )

    split_stats_df = pd.DataFrame(
        split_stats
    )

    split_stats_file = (
        metadata_root / "split_statistics.csv"
    )

    split_stats_df.to_csv(
        split_stats_file,
        index=False,
    )

    print(
        f"Written: {split_stats_file}"
    )

    # ========================================================
    # Optional physical dataset structure
    # ========================================================

    if CREATE_SYMLINKS:

        print("\n")
        print("=" * 80)
        print("CREATING DATASET STRUCTURE")
        print("=" * 80)

        if COPY_FILES:
            print("Mode: COPYING files")
        else:
            print("Mode: SYMLINKS")

        create_dataset_structure(
            "train",
            train_pairs,
            dataset_root,
            output_root,
            copy_files=COPY_FILES,
        )

        create_dataset_structure(
            "val",
            val_pairs,
            dataset_root,
            output_root,
            copy_files=COPY_FILES,
        )

        create_dataset_structure(
            "test",
            test_pairs,
            dataset_root,
            output_root,
            copy_files=COPY_FILES,
        )

        print(
            f"\nDataset structure created under:\n"
            f"{output_root}"
        )

    # ========================================================
    # JSON summary
    # ========================================================

    json_summary = build_json_summary(
        pair_df=pair_df,
        image_df=image_df,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        train_ratio=TRAIN_RATIO,
        seed=RANDOM_SEED,
    )

    json_file = (
        metadata_root / "dataset_summary.json"
    )

    with open(
        json_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            json_summary,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print(
        f"Written: {json_file}"
    )

    # ========================================================
    # Final report
    # ========================================================

    print("\n")
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print(
        f"""
Dataset:
    {dataset_root}

Processed output:
    {output_root}

Pair-wise split:
    Train: {len(train_pairs)} pairs
    Val  : {len(val_pairs)} pairs
    Test : {len(test_pairs)} pairs

Metadata:
    {metadata_root}

Important files:
    train.csv
    val.csv
    test.csv
    all_pairs.csv
    pair_analysis.csv
    image_analysis.csv
    dataset_summary.json
    *_numerical_statistics.csv
    *_resolution_distribution.csv
    *_channel_distribution.csv
    *_mode_distribution.csv
    split_statistics.csv
"""
    )


if __name__ == "__main__":
    main()