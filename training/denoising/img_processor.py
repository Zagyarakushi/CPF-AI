import os
import random
import json
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import tarfile
import tempfile

import numpy as np
import h5py
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from dataclasses import dataclass, asdict
from typing import Optional, List


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATASET_PATH = os.path.join(os.path.dirname(__file__), "../../training/denoising")
SPLITS_DIR = os.path.join(os.path.dirname(__file__), "../../training/splits")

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

BATCH_SIZE = 8
NUM_WORKERS = 4

SAVE_PROBABILITY = 0.05  # Probability of saving noise example visualizations


# -----------------------------------------------------------------------------
# Data structures
# -----------------------------------------------------------------------------
@dataclass
class SampleReference:
    dataset_path: str
    clean_ref: str
    noisy_ref: Optional[str] = None
    noise_type: Optional[str] = None
    noise_level: Optional[float] = None
    filename: Optional[str] = None
    image_type: str = "rgb"
    is_real_noisy: bool = False


# -----------------------------------------------------------------------------
# Archive I/O
# -----------------------------------------------------------------------------
class ArchiveReader:
    def __init__(self, dataset_path):
        self.dataset_path = str(dataset_path)
        self.archive = None
        self.archive_type = None

    def open(self):
        if self.archive is not None:
            return

        ext = "".join(Path(self.dataset_path).suffixes).lower()

        if ext.endswith(".zip"):
            self.archive = ZipFile(self.dataset_path, "r")
            self.archive_type = "zip"
        elif ext.endswith((".tar", ".tar.gz", ".tgz")):
            self.archive = tarfile.open(self.dataset_path, "r:*")
            self.archive_type = "tar"
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_path}")

    def read(self, filename):
        self.open()
        if self.archive_type == "zip":
            with self.archive.open(filename) as f:
                return f.read()
        elif self.archive_type == "tar":
            extracted = self.archive.extractfile(filename)
            if extracted is None:
                raise FileNotFoundError(filename)
            return extracted.read()

    def close(self):
        if self.archive is not None:
            self.archive.close()
            self.archive = None

    def __del__(self):
        self.close()


# -----------------------------------------------------------------------------
# Image loading
# -----------------------------------------------------------------------------
class ImageLoader:
    @staticmethod
    def load_rgb(data):
        img = Image.open(BytesIO(data)).convert("RGB")
        return np.asarray(img, dtype=np.float32) / 255.0

    @staticmethod
    def load_raw(data):
        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        try:
            with h5py.File(tmp_path, "r") as h5:
                image = h5["x"][()]
        finally:
            os.remove(tmp_path)

        image = image.astype(np.float32)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        return image

    @staticmethod
    def load(archive_reader, filename, image_type):
        data = archive_reader.read(filename)
        if image_type == "raw":
            return ImageLoader.load_raw(data)
        return ImageLoader.load_rgb(data)


# -----------------------------------------------------------------------------
# Reference builders (one sample per image — noise expansion happens AFTER split)
# -----------------------------------------------------------------------------
def _discover_files(dataset_path):
    """Return list of file names inside an archive."""
    dataset_path = Path(dataset_path)
    ext = "".join(dataset_path.suffixes).lower()

    if ext.endswith(".zip"):
        with ZipFile(dataset_path, "r") as archive:
            return [f for f in archive.namelist() if not f.endswith("/") and "METADATA" not in f]

    elif ext.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(dataset_path, "r:*") as archive:
            return [m.name for m in archive.getmembers() if m.isfile()]

    raise ValueError(f"Unsupported dataset: {dataset_path}")


def build_references(dataset_path):
    """Build one SampleReference per image (no noise expansion yet)."""
    dataset_path = Path(dataset_path)
    files = _discover_files(dataset_path)

    if "sidd" in dataset_path.stem.lower():
        return _build_sidd_references(dataset_path, files)
    return _build_flickr_references(dataset_path, files)


def _build_sidd_references(dataset_path, files):
    valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".mat")
    gt_files = sorted(f for f in files if "_GT_" in f and f.lower().endswith(valid_extensions))

    samples = []
    for gt_file in gt_files:
        noisy_file = gt_file.replace("_GT_", "_NOISY_")
        if noisy_file not in files:
            raise FileNotFoundError(f"Could not find noisy pair for {gt_file}")

        image_type = "raw" if gt_file.lower().endswith(".mat") else "rgb"
        samples.append(
            SampleReference(
                dataset_path=str(dataset_path),
                clean_ref=gt_file,
                noisy_ref=noisy_file,
                noise_type=None,
                noise_level=None,
                filename=Path(gt_file).stem,
                image_type=image_type,
                is_real_noisy=False,
            )
        )
    return samples


def _build_flickr_references(dataset_path, files):
    valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    image_files = sorted(f for f in files if f.lower().endswith(valid_extensions))

    return [
        SampleReference(
            dataset_path=str(dataset_path),
            clean_ref=filename,
            noisy_ref=None,
            noise_type=None,
            noise_level=None,
            filename=Path(filename).stem,
            image_type="rgb",
            is_real_noisy=False,
        )
        for filename in image_files
    ]


# -----------------------------------------------------------------------------
# Splitting & expansion
# -----------------------------------------------------------------------------
def split_references(references, train_percentage, val_percentage, seed=42):
    rng = random.Random(seed)
    references = references.copy()
    rng.shuffle(references)
    total = len(references)

    n_train = int(total * train_percentage / 100)
    n_val = int(total * val_percentage / 100)

    train = references[:n_train]
    val = references[n_train : n_train + n_val]
    test = references[n_train + n_val :]

    return train, val, test


def expand_flickr_noise(samples, noise_levels=None):
    """Expand RGB samples into one sample per (noise_type, noise_level) pair."""
    if noise_levels is None:
        noise_levels = NOISE_LEVELS

    expanded = []
    for sample in samples:
        if sample.image_type != "rgb":
            expanded.append(sample)
            continue
        for noise_type in NOISE_TYPES:
            for noise_level in noise_levels:
                expanded.append(
                    SampleReference(
                        dataset_path=sample.dataset_path,
                        clean_ref=sample.clean_ref,
                        noisy_ref=None,
                        noise_type=noise_type,
                        noise_level=noise_level,
                        filename=f"{sample.filename}_{noise_type}_{noise_level:.2f}",
                        image_type=sample.image_type,
                        is_real_noisy=False,
                    )
                )
    return expanded


def expand_sidd_noise(samples, noise_levels=None):
    """
    Expand SIDD samples.
    - The real noisy pair becomes the 0.10 level.
    - All other levels are synthetic noise applied to the clean GT.
    """
    if noise_levels is None:
        noise_levels = NOISE_LEVELS

    expanded = []
    for sample in samples:
        # Real noisy pair at 0.10
        expanded.append(
            SampleReference(
                dataset_path=sample.dataset_path,
                clean_ref=sample.clean_ref,
                noisy_ref=sample.noisy_ref,
                noise_type="real",
                noise_level=0.10,
                filename=f"{sample.filename}_real_0.10",
                image_type=sample.image_type,
                is_real_noisy=True,
            )
        )
        # Synthetic noise for remaining levels
        for noise_type in NOISE_TYPES:
            for noise_level in noise_levels:
                if abs(noise_level - 0.10) < 1e-6:
                    continue  # 0.10 is covered by the real noisy image
                expanded.append(
                    SampleReference(
                        dataset_path=sample.dataset_path,
                        clean_ref=sample.clean_ref,
                        noisy_ref=None,
                        noise_type=noise_type,
                        noise_level=noise_level,
                        filename=f"{sample.filename}_{noise_type}_{noise_level:.2f}",
                        image_type=sample.image_type,
                        is_real_noisy=False,
                    )
                )
    return expanded


# -----------------------------------------------------------------------------
# Split persistence (save / load)
# -----------------------------------------------------------------------------
def save_splits(train_samples, val_samples, test_samples, output_path):
    """Save split samples to a JSON file for later reuse."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "train": [asdict(s) for s in train_samples],
        "val": [asdict(s) for s in val_samples],
        "test": [asdict(s) for s in test_samples],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[save_splits] Splits saved to {output_path}")


def load_splits(output_path):
    """Load split samples from a JSON file."""
    with open(output_path, "r") as f:
        data = json.load(f)

    def _dict_to_sample(d):
        # Filter keys to only those accepted by SampleReference
        valid_keys = {f.name for f in SampleReference.__dataclass_fields__.values()}
        return SampleReference(**{k: v for k, v in d.items() if k in valid_keys})

    train = [_dict_to_sample(s) for s in data["train"]]
    val = [_dict_to_sample(s) for s in data["val"]]
    test = [_dict_to_sample(s) for s in data["test"]]

    print(f"[load_splits] Splits loaded from {output_path}")
    print(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


# -----------------------------------------------------------------------------
# PyTorch Dataset
# -----------------------------------------------------------------------------
class DenoisingDataset(Dataset):
    def __init__(self, samples, seed=42):
        self.samples = samples
        self.seed = seed
        self._archives = {}

    def __len__(self):
        return len(self.samples)

    def _get_archive(self, dataset_path):
        if dataset_path not in self._archives:
            self._archives[dataset_path] = ArchiveReader(dataset_path)
        return self._archives[dataset_path]

    def __getitem__(self, index):
        sample = self.samples[index]
        archive = self._get_archive(sample.dataset_path)

        clean = ImageLoader.load(archive, sample.clean_ref, sample.image_type)

        if sample.noisy_ref is not None and sample.is_real_noisy:
            # Real noisy pair (SIDD 0.10)
            noisy = ImageLoader.load(archive, sample.noisy_ref, sample.image_type)
        else:
            # Synthetic noise
            noise_seed = self.seed * 1_000_003 + index
            noise_level = sample.noise_level if sample.noise_level is not None else 0.10
            noisy = add_noise(
                clean,
                percentage=noise_level,
                noise_type=sample.noise_type,
                seed=noise_seed,
            )

        clean = torch.from_numpy(clean).float()
        noisy = torch.from_numpy(noisy).float()

        # PyTorch expects (C, H, W)
        if clean.ndim == 3:
            clean = clean.permute(2, 0, 1)
        if noisy.ndim == 3:
            noisy = noisy.permute(2, 0, 1)

        return noisy, clean


def create_datasets(
    dataset_path,
    train_percentage=80,
    val_percentage=10,
    noise_levels=None,
    seed=42,
    splits_path=None,
):
    """
    Build or load train/val/test datasets.

    Parameters
    ----------
    dataset_path : str
        Path to the dataset archive.
    train_percentage, val_percentage : float
        Split ratios.
    noise_levels : list[float] or None
        Noise levels to generate. Defaults to NOISE_LEVELS.
    seed : int
        Reproducibility seed.
    splits_path : str or None
        If provided, loads splits from this JSON path if it exists,
        otherwise creates splits, saves them here, and returns datasets.
    """
    if noise_levels is None:
        noise_levels = NOISE_LEVELS

    is_sidd = "sidd" in Path(dataset_path).stem.lower()

    # ------------------------------------------------------------------
    # Try loading existing splits
    # ------------------------------------------------------------------
    if splits_path is not None and Path(splits_path).exists():
        train_samples, val_samples, test_samples = load_splits(splits_path)
    else:
        # Build from scratch
        samples = build_references(dataset_path)
        print(f"Original samples: {len(samples)}")

        train_samples, val_samples, test_samples = split_references(
            samples, train_percentage, val_percentage, seed
        )

        if is_sidd:
            train_samples = expand_sidd_noise(train_samples, noise_levels)
            val_samples = expand_sidd_noise(val_samples, noise_levels)
            test_samples = expand_sidd_noise(test_samples, noise_levels)
        else:
            train_samples = expand_flickr_noise(train_samples, noise_levels)
            val_samples = expand_flickr_noise(val_samples, noise_levels)
            test_samples = expand_flickr_noise(test_samples, noise_levels)

        # Save for next time
        if splits_path is not None:
            save_splits(train_samples, val_samples, test_samples, splits_path)

    train_dataset = DenoisingDataset(train_samples, seed=seed)
    val_dataset = DenoisingDataset(val_samples, seed=seed)
    test_dataset = DenoisingDataset(test_samples, seed=seed)

    print(f"Train: {len(train_dataset)}")
    print(f"Validation: {len(val_dataset)}")
    print(f"Test: {len(test_dataset)}")

    return train_dataset, val_dataset, test_dataset


# -----------------------------------------------------------------------------
# Noise synthesis
# -----------------------------------------------------------------------------
def add_noise(image, percentage=0.10, noise_type="gaussian", seed=None):
    rng = np.random.default_rng(seed)
    img = image.astype(np.float32).copy()
    percentage = np.clip(percentage, 0.0, 1.0)

    if noise_type == "gaussian":
        sigma = 0.30 * percentage
        noise = rng.normal(0, sigma, img.shape)
        img += noise

    elif noise_type == "speckle":
        sigma = 0.50 * percentage
        noise = rng.normal(0, sigma, img.shape)
        img += img * noise

    elif noise_type == "salt_pepper":
        p = 0.20 * percentage
        mask = rng.random(img.shape[:2])

        salt = mask < (p / 2)
        pepper = (mask >= (p / 2)) & (mask < p)

        # Handle both grayscale (H, W) and RGB (H, W, C)
        if img.ndim == 3:
            salt = np.repeat(salt[..., None], img.shape[-1], axis=-1)
            pepper = np.repeat(pepper[..., None], img.shape[-1], axis=-1)

        img[salt] = 1.0
        img[pepper] = 0.0

    elif noise_type == "poisson":
        vals = int(256 * (1 + 10 * percentage))
        img = rng.poisson(img * vals) / vals

    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    return np.clip(img, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Streaming (generator-based)
# -----------------------------------------------------------------------------
def stream_dataset(dataset_path, shuffle=False, seed=42):
    random.seed(seed)
    dataset_path = Path(dataset_path)
    ext = "".join(dataset_path.suffixes).lower()

    # Open archive
    if ext.endswith(".zip"):
        archive = ZipFile(dataset_path)
        files = [
            f
            for f in archive.namelist()
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".mat"))
            and "METADATA" not in f
        ]
        archive_type = "zip"
    elif ext.endswith((".tar", ".tar.gz", ".tgz")):
        archive = tarfile.open(dataset_path, "r:*")
        files = [
            m.name
            for m in archive.getmembers()
            if m.isfile()
            and m.name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".mat"))
        ]
        archive_type = "tar"
    else:
        raise ValueError(f"Unsupported dataset: {dataset_path}")

    # Image loaders
    def _read_data(name):
        if archive_type == "zip":
            with archive.open(name) as f:
                return f.read()
        return archive.extractfile(name).read()

    def load_png(name):
        data = _read_data(name)
        return np.asarray(Image.open(BytesIO(data)).convert("RGB"), dtype=np.float32) / 255.0

    def load_raw(name):
        data = _read_data(name)
        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            with h5py.File(tmp_path, "r") as h5:
                img = h5["x"][()]
        finally:
            os.remove(tmp_path)

        img = img.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        return img

    def load_image(name):
        if name.lower().endswith(".mat"):
            return load_raw(name)
        return load_png(name)

    # Streaming
    try:
        if "sidd" in dataset_path.stem.lower():
            gt_files = sorted(f for f in files if "_GT_" in f)
            if shuffle:
                random.shuffle(gt_files)

            for gt_name in gt_files:
                noisy_name = gt_name.replace("_GT_", "_NOISY_")
                yield {
                    "filename": Path(gt_name).stem,
                    "clean": load_image(gt_name),
                    "noisy": load_image(noisy_name),
                    "type": "raw" if gt_name.lower().endswith(".mat") else "rgb",
                    "no_noise": False,
                }
        else:
            image_files = files
            if shuffle:
                random.shuffle(image_files)

            for fname in image_files:
                img = load_image(fname)
                yield {
                    "filename": Path(fname).stem,
                    "clean": img,
                    "noisy": img,
                    "type": "rgb",
                    "no_noise": True,
                }
    finally:
        archive.close()


def split_dataset(dataset_path, train_percentage=80, val_percentage=10, seed=42):
    if train_percentage < 0 or val_percentage < 0:
        raise ValueError("Percentages cannot be negative.")
    if train_percentage + val_percentage > 100:
        raise ValueError("train_percentage + val_percentage must be <= 100.")

    samples = list(stream_dataset(dataset_path, shuffle=False, seed=seed))
    rng = random.Random(seed)
    rng.shuffle(samples)

    n_samples = len(samples)
    n_train = int(n_samples * train_percentage / 100)
    n_val = int(n_samples * val_percentage / 100)
    n_test = n_samples - n_train - n_val

    train_samples = samples[:n_train]
    val_samples = samples[n_train : n_train + n_val]
    test_samples = samples[n_train + n_val :]

    print(f"{Path(dataset_path).name}: {n_samples} total")
    print(f"  Train: {len(train_samples)} ({len(train_samples) / n_samples * 100:.2f}%)")
    print(f"  Val:   {len(val_samples)} ({len(val_samples) / n_samples * 100:.2f}%)")
    print(f"  Test:  {len(test_samples)} ({len(test_samples) / n_samples * 100:.2f}%)")

    return train_samples, val_samples, test_samples


# -----------------------------------------------------------------------------
# Main runner
# -----------------------------------------------------------------------------
def run():
    """
    Creates (or loads cached) train/val/test splits for every dataset found.
    
    Flickr2K  -> synthetic noise for every (type, level) combination
    SIDD      -> real noisy image at 0.10, synthetic noise for all other levels
    """
    os.makedirs(SPLITS_DIR, exist_ok=True)
    print(f"Datasets found in {DATASET_PATH}: {DATASETS}")
    print(f"Splits will be cached in: {SPLITS_DIR}\n")

    all_datasets = {}

    for dataset_path in DATASETS[::-1]:
        dataset_name = Path(dataset_path).stem
        splits_path = os.path.join(SPLITS_DIR, f"{dataset_name}_splits.json")

        print(f"{'='*60}")
        print(f"Processing dataset: {dataset_name}")
        print(f"{'='*60}")

        # Create or load splits
        train_ds, val_ds, test_ds = create_datasets(
            dataset_path=dataset_path,
            train_percentage=TRAIN_PERCENTAGE,
            val_percentage=VAL_PERCENTAGE,
            noise_levels=NOISE_LEVELS,
            seed=DATASET_SEED,
            splits_path=splits_path,
        )

        # Quick sanity check: fetch one sample from each split
        for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
            if len(ds) == 0:
                continue
            noisy, clean = ds[0]
            print(
                f"  [{split_name:5s}] sample 0 -> "
                f"clean: {clean.shape}, noisy: {noisy.shape}, "
                f"dtype: {clean.dtype}"
            )

        all_datasets[dataset_name] = {
            "train": train_ds,
            "val": val_ds,
            "test": test_ds,
        }

        print()

    print(f"All done. Cached splits available in {SPLITS_DIR}")
    return all_datasets


if __name__ == "__main__":
    run()