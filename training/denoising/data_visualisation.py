#http://130.63.97.225/share/SIDD_Medium_Raw.zip
from pathlib import Path
import tarfile
from scipy.io import loadmat
import h5py
import os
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
        print(f"Analysis for {file}:")
        print(df.head())
        print(df["channels"].value_counts())
        print(df["mode"].value_counts())
        print(df[["width","height"]].describe())
