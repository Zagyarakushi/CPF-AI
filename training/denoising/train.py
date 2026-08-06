import os
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import logging
import tqdm
import numpy as np
import zipfile
import tarfile

VTRM_KERNEL_SIZE = 512
DATASET_PATH = os.path.join(os.path.dirname(__file__), "../../training/denoising")
DATASETS = list(filter(lambda x: x.endswith(".zip") or x.endswith(".tar.gz"), os.listdir(DATASET_PATH)))

def stream_datasets():
    