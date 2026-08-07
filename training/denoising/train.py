import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import tempfile
from scipy.io import loadmat
import h5py
import logging
import tqdm
import numpy as np
from zipfile import ZipFile
import tarfile
from pathlib import Path
from PIL import Image
from io import BytesIO
import random
import matplotlib.pyplot as plt

VTRM_KERNEL_SIZE = 512
DATASET_PATH = os.path.join(os.path.dirname(__file__), "../../training/denoising")
DATASETS = list(filter(lambda x: x.endswith(".zip") or x.endswith(".tar"), os.listdir(DATASET_PATH)))
SAVE_PROBABILITY = 0.001  
NOISE_TYPES = ["gaussian", "speckle", "salt_pepper", "poisson"]
NOISE_PERCENTAGE = random.uniform(0.05, 0.80)  # 5% to 80% noise

def add_noise(
    image,
    percentage=0.10,
    noise_type="gaussian",
    seed=None,
):
    """
    Add synthetic noise to an image.

    Parameters
    ----------
    image : np.ndarray
        Image normalized to [0,1].

    percentage : float
        Noise intensity.
        0.0 = no noise
        1.0 = maximum supported noise

    noise_type : str
        "gaussian"
        "speckle"
        "salt_pepper"
        "poisson"

    Returns
    -------
    np.ndarray
        Noisy image clipped to [0,1].
    """

    rng = np.random.default_rng(seed)

    img = image.astype(np.float32).copy()

    percentage = np.clip(percentage, 0.0, 1.0)

    ####################################################
    # Gaussian
    ####################################################

    if noise_type == "gaussian":

        sigma = 0.30 * percentage

        noise = rng.normal(
            0,
            sigma,
            img.shape,
        )

        img += noise

    ####################################################
    # Speckle
    ####################################################

    elif noise_type == "speckle":

        sigma = 0.50 * percentage

        noise = rng.normal(
            0,
            sigma,
            img.shape,
        )

        img += img * noise

    ####################################################
    # Salt & Pepper
    ####################################################

    elif noise_type == "salt_pepper":

        p = 0.20 * percentage

        mask = rng.random(img.shape[:2])

        salt = mask < (p / 2)
        pepper = (mask >= (p / 2)) & (mask < p)

        salt = np.repeat(salt[..., None], img.shape[-1], axis=-1)
        pepper = np.repeat(pepper[..., None], img.shape[-1], axis=-1)

        img[salt] = 1.0
        img[pepper] = 0.0

    ####################################################
    # Poisson
    ####################################################

    elif noise_type == "poisson":

        vals = int(256 * (1 + 10 * percentage))

        img = rng.poisson(img * vals) / vals

    else:

        raise ValueError(noise_type)

    return np.clip(img, 0.0, 1.0)

def save_noise_examples(
    clean,
    noisy_images,
    filename,
    output_dir="noise_examples",
):
    """
    Saves one figure containing the original image and
    every noisy version.

    Parameters
    ----------
    clean : ndarray

    noisy_images : dict
        {
            "Gaussian": image,
            "Poisson": image,
            ...
        }
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    n = len(noisy_images) + 1

    fig, ax = plt.subplots(
        1,
        n,
        figsize=(5 * n, 5),
    )

    ########################################################
    # Original
    ########################################################

    if clean.ndim == 2:
        ax[0].imshow(clean, cmap="gray", vmin=0, vmax=1)
    else:
        ax[0].imshow(clean)

    ax[0].set_title("Original")
    ax[0].axis("off")

    ########################################################
    # Noisy versions
    ########################################################

    for i, (name, img) in enumerate(noisy_images.items(), start=1):

        if img.ndim == 2:
            ax[i].imshow(img, cmap="gray", vmin=0, vmax=1)
        else:
            ax[i].imshow(img)

        ax[i].set_title(name)
        ax[i].axis("off")

    plt.tight_layout()

    plt.savefig(
        output_dir / f"{filename}.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)

def stream_dataset(dataset_path, shuffle=False, seed=42):
    """
    Streams paired samples from a dataset.

    Returns
    -------
    dict
        filename : image name
        clean    : clean image (numpy float32 [0,1])
        noisy    : noisy image (numpy float32 [0,1])
        type     : "rgb" or "raw"

    Flickr:
        clean == noisy

    SIDD:
        clean = GT
        noisy = NOISY
    """

    random.seed(seed)
    ext = "".join(Path(dataset_path).suffixes).lower()

    ############################################################
    # Open archive
    ############################################################

    if ext.endswith(".zip"):

        archive = ZipFile(dataset_path)

        files = [
            f for f in archive.namelist()
            if (
                f.lower().endswith(
                    (
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".bmp",
                        ".tif",
                        ".tiff",
                        ".mat",
                    )
                )
                and "METADATA" not in f
            )
        ]

        archive_type = "zip"

    elif ext.endswith((".tar", ".tar.gz", ".tgz")):

        archive = tarfile.open(dataset_path, "r:*")

        files = [
            m.name
            for m in archive.getmembers()
            if m.name.lower().endswith(
                (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".bmp",
                    ".tif",
                    ".tiff",
                )
            )
        ]

        archive_type = "tar"

    else:
        raise ValueError(dataset_path)

    ############################################################
    # Image loaders
    ############################################################

    def load_png(name):

        if archive_type == "zip":

            with archive.open(name) as f:
                data = f.read()

        else:

            data = archive.extractfile(name).read()

        return (
            np.asarray(
                Image.open(BytesIO(data)).convert("RGB"),
                dtype=np.float32,
            )
            / 255.0
        )

    def load_raw(name):

        with archive.open(name) as f:

            with tempfile.NamedTemporaryFile(
                suffix=".mat",
                delete=False,
            ) as tmp:

                tmp.write(f.read())
                tmp_path = tmp.name

        try:

            with h5py.File(tmp_path, "r") as h5:

                img = h5["x"][()]

        finally:

            os.remove(tmp_path)

        img = img.astype(np.float32)

        img = (img - img.min()) / (
            img.max() - img.min() + 1e-8
        )

        return img

    def load_image(name):

        if name.lower().endswith(".mat"):
            return load_raw(name)

        return load_png(name)

    ############################################################
    # Streaming
    ############################################################

    try:

        ########################################################
        # SIDD
        ########################################################

        if "sidd" in Path(dataset_path).stem.lower():

            gt_files = sorted(
                f
                for f in files
                if "_GT_" in f
            )

            if shuffle:
                random.shuffle(gt_files)

            for gt_name in gt_files:

                noisy_name = gt_name.replace(
                    "_GT_",
                    "_NOISY_",
                )

                yield {
                    "filename": Path(gt_name).stem,
                    "clean": load_image(gt_name),
                    "noisy": load_image(noisy_name),
                    "type": (
                        "raw"
                        if gt_name.lower().endswith(".mat")
                        else "rgb"
                    ),
                    "no_noise": False,
                }

        ########################################################
        # Flickr / Generic RGB datasets
        ########################################################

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


def run():
    """
    Runs the training script for denoising models.

    This function initializes the training process, sets up the necessary configurations,
    and starts the training loop for denoising models.
    """
    print(f"Datasets found in {DATASET_PATH}: {DATASETS}")
    for dataset in DATASETS[::-1]:
        print(f"Processing dataset: {dataset}")
        for sample in stream_dataset(dataset):

            clean = sample["clean"]
            noisy = None

            if not sample["no_noise"]:
                noisy = sample["noisy"]
            else:
                clean = sample["clean"]

                noise_images = {
                    "Gaussian": add_noise(clean, NOISE_PERCENTAGE, "gaussian"),
                    "Poisson": add_noise(clean, NOISE_PERCENTAGE, "poisson"),
                    "Speckle": add_noise(clean, NOISE_PERCENTAGE, "speckle"),
                    "Salt&Pepper": add_noise(clean, NOISE_PERCENTAGE, "salt_pepper"),
                }

                if np.random.rand() < SAVE_PROBABILITY:
                    print(f"Saving noise examples for {sample['filename']}")
                    save_noise_examples(
                        clean,
                        noise_images,
                        sample["filename"],
                    )

            print(f"{sample['filename']} -> Clean shape: {clean.shape}, Noisy shape: {noisy.shape if noisy is not None else 'N/A'}")

if __name__ == "__main__":
    run()