#http://130.63.97.225/share/SIDD_Medium_Raw.zip
from pathlib import Path
import tarfile
from scipy.io import loadmat
import h5py
import os
import random
import matplotlib.pyplot as plt
from zipfile import ZipFile
from PIL import Image
from io import BytesIO
import pandas as pd
import numpy as np
from tqdm import tqdm
import tempfile


with ZipFile("SIDD_Medium.zip") as z:
    mats = [f for f in z.namelist()
            if "_RAW_" in f and f.endswith(".MAT")
            and "METADATA" not in f]

    fname = mats[0]

    with z.open(fname) as f:
        raw = f.read()

    with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

try:
    with h5py.File(tmp_path, "r") as h5:
        print("Keys:", list(h5.keys()))

        def walk(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(name, obj.shape, obj.dtype)

        h5.visititems(walk)

finally:
    os.remove(tmp_path)


# def analyze_sidd_raw(zip_path= "SIDD_Medium.zip"):
#     rows = []

#     with h5py.File(tmp_path, "r") as h5:
#         ds = h5["x"]      # don't use [:] unless you need pixel values
#     arr = ds[()]
#     rows.append({
#         "file": fname,
#         "width": ds.shape[1],
#         "height": ds.shape[0],
#         "channels": 1,
#         "dtype": str(ds.dtype),
#         "min": float(arr.min()),
#         "max": float(arr.max()),
#         "mean": float(arr.mean()),
#         "std": float(arr.std()),
#     })

#     return pd.DataFrame(rows)

def analyze_sidd_raw(zip_path="SIDD_Medium.zip"):
    rows = []

    with ZipFile(zip_path, "r") as z:
        mats = [
            f for f in z.namelist()
            if f.endswith(".MAT")
            and "_RAW_" in f
            and "METADATA" not in f
        ]

        print(f"Found {len(mats)} RAW images")

        for fname in tqdm(mats):
            with z.open(fname) as src:
                with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tmp:
                    tmp.write(src.read())
                    tmp_path = tmp.name

            try:
                with h5py.File(tmp_path, "r") as h5:
                    ds = h5["x"]
                    arr = ds[...]

                    rows.append({
                        "file": fname,
                        "width": ds.shape[1],
                        "height": ds.shape[0],
                        "channels": 1,
                        "format": "MATLAB v7.3 (HDF5)",
                        "dtype": str(ds.dtype),
                        "min": float(arr.min()),
                        "max": float(arr.max()),
                        "mean": float(arr.mean()),
                        "std": float(arr.std()),
                    })

            finally:
                os.remove(tmp_path)

    df = pd.DataFrame(rows)

    print("\n========== SIDD RAW Summary ==========")
    print(f"Images   : {len(df)}")
    print(f"Channels :\n{df['channels'].value_counts()}\n")
    print(f"Format   :\n{df['format'].value_counts()}\n")
    print(f"DType    :\n{df['dtype'].value_counts()}\n")
    print(df[["width", "height"]].describe())
    print(df[["min", "max", "mean", "std"]].describe())

    return df


def analyze_zip(zip_path):
    rows = []

    with ZipFile(zip_path) as z:
        print("Files:", len(z.namelist()))
        print(z.namelist()[:30])
    with ZipFile(zip_path, 'r') as z:
        image_files = [
            f for f in z.namelist()
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
        ]

        for fname in tqdm(image_files):
            try:
                with z.open(fname) as f:
                    img = Image.open(BytesIO(f.read()))
                    img.load()

                rows.append({
                    "file": fname,
                    "width": img.width,
                    "height": img.height,
                    "channels": len(img.getbands()),
                    "mode": img.mode,
                    "format": img.format,
                })
            except Exception as e:
                print(fname, e)

    return pd.DataFrame(rows)

def analyze_tar(tar_path):
    rows = []

    with tarfile.open(tar_path, "r:*") as tar:
        members = [
            m for m in tar.getmembers()
            if m.name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
        ]

        for member in tqdm(members):
            try:
                f = tar.extractfile(member)
                if f is None:
                    continue

                img = Image.open(BytesIO(f.read()))
                img.load()

                rows.append({
                    "file": member.name,
                    "width": img.width,
                    "height": img.height,
                    "channels": len(img.getbands()),
                    "mode": img.mode,
                    "format": img.format,
                })

            except Exception as e:
                print(member.name, e)

    return pd.DataFrame(rows)

def review_dataset(dataset_path, n_samples=10, output_root="dataset_review", seed=42):
    """
    Review random samples from a dataset.

    Flickr:
        RGB | R | G | B

    SIDD sRGB:
        GT RGB | Diff | R | G | B
        NOISY  | Diff | R | G | B

    SIDD RAW:
        GT RAW | Diff | R | Gr | Gb | B
        NOISY  | Diff | R | Gr | Gb | B
    """

    random.seed(seed)

    output_dir = Path(output_root) / Path(dataset_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    ext = "".join(Path(dataset_path).suffixes).lower()

    ####################################################################
    # Open archive
    ####################################################################

    if ext.endswith(".zip"):

        archive = ZipFile(dataset_path)

        files = [
            f for f in archive.namelist()
            if (
                f.lower().endswith(
                    (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".mat")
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
                (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
            )
        ]

        archive_type = "tar"

    else:
        raise ValueError(dataset_path)

    print(f"Saving review images to {output_dir}")

    ####################################################################
    # Helper functions
    ####################################################################

    def load_png(name):

        if archive_type == "zip":
            with archive.open(name) as f:
                data = f.read()
        else:
            f = archive.extractfile(name)
            data = f.read()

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

        img = (img - img.min()) / (img.max() - img.min() + 1e-8)

        return img

    ####################################################################
    # SIDD DATASETS
    ####################################################################

    if "SIDD" in dataset_path:

        if archive_type != "zip":
            raise RuntimeError("SIDD datasets must be ZIP archives.")

        gt_files = [
            f for f in files
            if "_GT_" in f
        ]

        selected = random.sample(
            gt_files,
            min(n_samples, len(gt_files))
        )

        print(f"Reviewing {len(selected)} GT/NOISY pairs")

        for gt_name in selected:

            noisy_name = gt_name.replace("_GT_", "_NOISY_")

            ############################################################
            # sRGB
            ############################################################

            if gt_name.lower().endswith(".png"):

                gt = load_png(gt_name)
                noisy = load_png(noisy_name)

                diff = np.abs(noisy - gt)

                fig, ax = plt.subplots(
                    2,
                    5,
                    figsize=(22, 9)
                )

                titles = [
                    "RGB",
                    "|Noisy-GT|",
                    "Red",
                    "Green",
                    "Blue",
                ]

                for row, img in enumerate([gt, noisy]):

                    ax[row, 0].imshow(img)

                    ax[row, 1].imshow(
                        diff,
                        vmin=0,
                        vmax=0.10,
                    )

                    for c in range(3):

                        channel = np.zeros_like(img)

                        channel[:, :, c] = img[:, :, c]

                        ax[row, c + 2].imshow(channel)

                    for c in range(5):
                        ax[row, c].set_title(titles[c])

                ax[0, 0].set_ylabel("GT", fontsize=14)
                ax[1, 0].set_ylabel("NOISY", fontsize=14)

            ############################################################
            # RAW
            ############################################################

            else:

                gt = load_raw(gt_name)
                noisy = load_raw(noisy_name)

                diff = np.abs(noisy - gt)

                gt_planes = [
                    gt,
                    diff,
                    gt[0::2, 0::2],
                    gt[0::2, 1::2],
                    gt[1::2, 0::2],
                    gt[1::2, 1::2],
                ]

                noisy_planes = [
                    noisy,
                    diff,
                    noisy[0::2, 0::2],
                    noisy[0::2, 1::2],
                    noisy[1::2, 0::2],
                    noisy[1::2, 1::2],
                ]

                titles = [
                    "RAW",
                    "|Noisy-GT|",
                    "R",
                    "Gr",
                    "Gb",
                    "B",
                ]

                fig, ax = plt.subplots(
                    2,
                    6,
                    figsize=(26, 9),
                )

                for i in range(6):

                    ax[0, i].imshow(
                        gt_planes[i],
                        cmap="gray",
                        vmin=0,
                        vmax=1,
                    )

                    ax[1, i].imshow(
                        noisy_planes[i],
                        cmap="gray",
                        vmin=0,
                        vmax=1,
                    )

                    ax[0, i].set_title(titles[i])

                ax[0, 0].set_ylabel("GT", fontsize=14)
                ax[1, 0].set_ylabel("NOISY", fontsize=14)

            for a in ax.ravel():
                a.axis("off")

            plt.suptitle(Path(gt_name).stem)

            outfile = (
                output_dir
                / f"{Path(gt_name).stem}_pair.png"
            )

            plt.tight_layout()

            plt.savefig(
                outfile,
                dpi=250,
                bbox_inches="tight",
            )

            plt.close(fig)
                ####################################################################
    # FLICKR (or any non-SIDD RGB dataset)
    ####################################################################

    else:

        samples = random.sample(
            files,
            min(n_samples, len(files))
        )

        print(f"Reviewing {len(samples)} random images")

        for fname in samples:

            img = load_png(fname)

            R = np.zeros_like(img)
            G = np.zeros_like(img)
            B = np.zeros_like(img)

            R[..., 0] = img[..., 0]
            G[..., 1] = img[..., 1]
            B[..., 2] = img[..., 2]

            fig, ax = plt.subplots(
                1,
                4,
                figsize=(18, 5),
            )

            ax[0].imshow(img)
            ax[0].set_title("RGB")

            ax[1].imshow(R)
            ax[1].set_title("Red")

            ax[2].imshow(G)
            ax[2].set_title("Green")

            ax[3].imshow(B)
            ax[3].set_title("Blue")

            for a in ax:
                a.axis("off")

            plt.suptitle(Path(fname).stem)

            outfile = (
                output_dir /
                f"{Path(fname).stem}.png"
            )

            plt.tight_layout()

            plt.savefig(
                outfile,
                dpi=250,
                bbox_inches="tight",
            )

            plt.close(fig)

    ####################################################################
    # Cleanup
    ####################################################################

    archive.close()

    print(f"Saved review images to {output_dir}")


def analyze_archive(path):
    ext = "".join(Path(path).suffixes)
    print(f"Analyzing archive: {path} with extension: {ext}")

    if path.lower().startswith("sidd_medium") and "srgb" not in path.lower():
        return analyze_sidd_raw(path)

    if ext.endswith(".zip"):
        return analyze_zip(path)

    if ext.endswith((".tar", ".tar.gz", ".tgz")):
        return analyze_tar(path)

    raise ValueError(f"Unsupported archive: {ext}")

if __name__ == "__main__":
    for file in ["Flickr2K.tar", "SIDD_Medium_Srgb.zip", "SIDD_Medium.zip"]:
        df = analyze_archive(file)

        print(f"\nAnalysis for {file}:")
        print(df.head())

        if "channels" in df.columns:
            print(df["channels"].value_counts())

        if "mode" in df.columns:
            print(df["mode"].value_counts())

        if "format" in df.columns:
            print(df["format"].value_counts())

        if {"width", "height"} <= set(df.columns):
            print(df[["width", "height"]].describe())

        if {"min", "max", "mean", "std"} <= set(df.columns):
            print(df[["min", "max", "mean", "std"]].describe())

        review_dataset(file)
