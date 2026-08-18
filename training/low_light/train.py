import argparse
import os
import random

import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional.image import (
    structural_similarity_index_measure,
)

from models.low_light.illuwavemamba3 import IlluWaveMamba3
from models.low_light.wavelet import DWT
from training.low_light.preprocessor import LowLightDataset


# ==========================================================
# Configuration
# ==========================================================

NUM_EPOCHS = 50
BATCH_SIZE = 4

LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4

IMAGE_SIZE = 256
NUM_WORKERS = 0

MODEL_DIM = 64
NUM_MAMBA_BLOCKS = 2

VALIDATION_SPLIT = 0.10
SEED = 42

CHECKPOINT_DIR = "checkpoints/low_light"

BEST_CHECKPOINT_PATH = (
    f"{CHECKPOINT_DIR}/best_illuwavemamba3.pth"
)

LAST_CHECKPOINT_PATH = (
    f"{CHECKPOINT_DIR}/last_illuwavemamba3.pth"
)

HISTORY_PATH = (
    f"{CHECKPOINT_DIR}/training_history.pth"
)

SPLIT_PATH = (
    f"{CHECKPOINT_DIR}/dataset_split.pth"
)


# ==========================================================
# Reproducibility
# ==========================================================


def set_seed(seed):
    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ==========================================================
# Loss
# ==========================================================


class LowLightLoss(nn.Module):
    def __init__(
        self,
        wavelet_weight=0.1,
        ssim_weight=0.2,
    ):
        super().__init__()

        self.wavelet_weight = wavelet_weight
        self.ssim_weight = ssim_weight

        self.dwt = DWT()

    # ======================================================
    # Wavelet loss
    # ======================================================

    def wavelet_loss(
        self,
        prediction,
        target,
    ):
        pred_LL, pred_HL, pred_LH, pred_HH = self.dwt(
            prediction
        )

        target_LL, target_HL, target_LH, target_HH = self.dwt(
            target
        )

        loss_LL = F.l1_loss(
            pred_LL,
            target_LL,
        )

        loss_HL = F.l1_loss(
            pred_HL,
            target_HL,
        )

        loss_LH = F.l1_loss(
            pred_LH,
            target_LH,
        )

        loss_HH = F.l1_loss(
            pred_HH,
            target_HH,
        )

        return (
            0.5 * loss_LL
            + loss_HL
            + loss_LH
            + loss_HH
        )

    # ======================================================
    # Combined loss
    # ======================================================

    def forward(
        self,
        prediction,
        target,
    ):
        target = torch.clamp(
            target,
            0.0,
            1.0,
        )

        l1 = F.l1_loss(
            prediction,
            target,
        )

        ssim = structural_similarity_index_measure(
            torch.clamp(prediction, 0.0, 1.0),
            target,
            data_range=1.0,
        )

        ssim_loss = 1.0 - ssim

        wavelet = self.wavelet_loss(
            prediction,
            target,
        )

        total = (
            l1
            + self.ssim_weight * ssim_loss
            + self.wavelet_weight * wavelet
        )

        return total, {
            "l1": l1.detach().item(),
            "ssim": ssim.detach().item(),
            "wavelet": wavelet.detach().item(),
            "total": total.detach().item(),
        }


# ==========================================================
# Train one epoch
# ==========================================================


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    scaler,
):
    model.train()

    running_total = 0.0
    running_l1 = 0.0
    running_ssim = 0.0
    running_wavelet = 0.0

    total_samples = 0

    for low, high in dataloader:
        low = low.to(
            device,
            non_blocking=True,
        )

        high = high.to(
            device,
            non_blocking=True,
        )

        batch_size = low.size(0)
        total_samples += batch_size

        optimizer.zero_grad(
            set_to_none=True
        )

        # ==================================================
        # Forward
        # ==================================================

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            output = model(low)

            loss, metrics = criterion(
                output,
                high,
            )

        # ==================================================
        # NaN / Inf protection
        # ==================================================

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Training produced NaN/Inf loss."
            )

        # ==================================================
        # Backpropagation
        # ==================================================

        if scaler.is_enabled():
            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

        # ==================================================
        # Accumulate weighted metrics
        # ==================================================

        running_total += (
            metrics["total"] * batch_size
        )

        running_l1 += (
            metrics["l1"] * batch_size
        )

        running_ssim += (
            metrics["ssim"] * batch_size
        )

        running_wavelet += (
            metrics["wavelet"] * batch_size
        )

    if total_samples == 0:
        raise RuntimeError(
            "Training dataloader is empty."
        )

    return {
        "loss": running_total / total_samples,
        "l1": running_l1 / total_samples,
        "ssim": running_ssim / total_samples,
        "wavelet": running_wavelet / total_samples,
    }


# ==========================================================
# Validation
# ==========================================================


@torch.inference_mode()
def validate(
    model,
    dataloader,
    criterion,
    device,
):
    model.eval()

    running_total = 0.0
    running_l1 = 0.0
    running_ssim = 0.0
    running_wavelet = 0.0

    total_samples = 0

    for low, high in dataloader:
        low = low.to(
            device,
            non_blocking=True,
        )

        high = high.to(
            device,
            non_blocking=True,
        )

        batch_size = low.size(0)
        total_samples += batch_size

        # Full precision validation.
        output = model(low)

        loss, metrics = criterion(
            output,
            high,
        )

        running_total += (
            metrics["total"] * batch_size
        )

        running_l1 += (
            metrics["l1"] * batch_size
        )

        running_ssim += (
            metrics["ssim"] * batch_size
        )

        running_wavelet += (
            metrics["wavelet"] * batch_size
        )

    if total_samples == 0:
        raise RuntimeError(
            "Validation dataloader is empty."
        )

    return {
        "loss": running_total / total_samples,
        "l1": running_l1 / total_samples,
        "ssim": running_ssim / total_samples,
        "wavelet": running_wavelet / total_samples,
    }


# ==========================================================
# Save checkpoint
# ==========================================================


def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    best_val_loss,
    history,
    train_indices,
    val_indices,
):
    checkpoint = {
        "epoch": epoch,

        "model_state_dict": (
            model.state_dict()
        ),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "scheduler_state_dict": (
            scheduler.state_dict()
        ),

        "scaler_state_dict": (
            scaler.state_dict()
        ),

        "best_val_loss": best_val_loss,

        "history": history,

        "train_indices": train_indices,

        "val_indices": val_indices,

        "config": {
            "model_dim": MODEL_DIM,
            "num_mamba_blocks": NUM_MAMBA_BLOCKS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "image_size": IMAGE_SIZE,
            "validation_split": VALIDATION_SPLIT,
            "seed": SEED,
        },
    }

    torch.save(
        checkpoint,
        path,
    )


# ==========================================================
# Load checkpoint
# ==========================================================


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    device,
):
    print()
    print("=" * 70)
    print("RESUMING TRAINING")
    print("=" * 70)
    print(f"Checkpoint: {path}")

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    # ======================================================
    # Model
    # ======================================================

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # ======================================================
    # Optimizer
    # ======================================================

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    # ======================================================
    # Scheduler
    # ======================================================

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    # ======================================================
    # AMP scaler
    # ======================================================

    if (
        "scaler_state_dict" in checkpoint
        and checkpoint["scaler_state_dict"]
    ):
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    # ======================================================
    # Epoch
    # ======================================================

    start_epoch = checkpoint["epoch"]

    # ======================================================
    # Best validation loss
    # ======================================================

    best_val_loss = checkpoint.get(
        "best_val_loss",
        float("inf"),
    )

    # ======================================================
    # History
    # ======================================================

    history = checkpoint.get(
        "history",
        {
            "train_loss": [],
            "val_loss": [],
            "train_l1": [],
            "val_l1": [],
            "train_ssim": [],
            "val_ssim": [],
            "train_wavelet": [],
            "val_wavelet": [],
        },
    )

    # ======================================================
    # Dataset split
    # ======================================================

    train_indices = checkpoint.get(
        "train_indices"
    )

    val_indices = checkpoint.get(
        "val_indices"
    )

    print(
        f"Checkpoint epoch: {start_epoch}"
    )

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    print(
        f"Resuming from epoch "
        f"{start_epoch + 1}"
    )

    if train_indices is not None:
        print(
            f"Saved training split: "
            f"{len(train_indices)} images"
        )

    if val_indices is not None:
        print(
            f"Saved validation split: "
            f"{len(val_indices)} images"
        )

    print("=" * 70)
    print()

    return (
        start_epoch,
        best_val_loss,
        history,
        train_indices,
        val_indices,
    )


# ==========================================================
# Create dataset split
# ==========================================================


def create_datasets():
    # ======================================================
    # Load complete training dataset
    #
    # This dataset is ONLY used to determine the indices.
    # ======================================================

    full_dataset = LowLightDataset(
        low_dir="dataset/Real_captured/Train/Low",
        normal_dir="dataset/Real_captured/Train/Normal",
        patch_size=IMAGE_SIZE,
        augment=False,
        random_crop=False,
        full_resolution=False,
    )

    total_images = len(full_dataset)

    print(
        f"Total training images: "
        f"{total_images}"
    )

    if total_images < 2:
        raise RuntimeError(
            "Dataset must contain at least 2 images."
        )

    # ======================================================
    # Split indices
    # ======================================================

    indices = list(range(total_images))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=VALIDATION_SPLIT,
        random_state=SEED,
        shuffle=True,
    )

    # ======================================================
    # Training dataset
    #
    # IMPORTANT:
    #
    # Augmentation is enabled ONLY here.
    #
    # Random crops are enabled ONLY here.
    # ======================================================

    train_base_dataset = LowLightDataset(
        low_dir="dataset/Real_captured/Train/Low",
        normal_dir="dataset/Real_captured/Train/Normal",
        patch_size=IMAGE_SIZE,
        augment=True,
        random_crop=True,
        full_resolution=False,
    )

    train_dataset = Subset(
        train_base_dataset,
        train_indices,
    )

    # ======================================================
    # Validation dataset
    #
    # IMPORTANT:
    #
    # No augmentation.
    #
    # No random crop.
    #
    # Therefore validation is deterministic.
    # ======================================================

    val_base_dataset = LowLightDataset(
        low_dir="dataset/Real_captured/Train/Low",
        normal_dir="dataset/Real_captured/Train/Normal",
        patch_size=IMAGE_SIZE,
        augment=False,
        random_crop=False,
        full_resolution=False,
    )

    val_dataset = Subset(
        val_base_dataset,
        val_indices,
    )

    # ======================================================
    # Verify split
    # ======================================================

    train_set = set(train_indices)
    val_set = set(val_indices)

    if train_set.intersection(val_set):
        raise RuntimeError(
            "Training and validation sets overlap."
        )

    print(
        f"Training images:   "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation images: "
        f"{len(val_dataset)}"
    )

    print(
        f"Validation ratio:   "
        f"{len(val_dataset) / total_images:.2%}"
    )

    return (
        train_dataset,
        val_dataset,
        train_indices,
        val_indices,
    )


# ==========================================================
# Training pipeline
# ==========================================================


def train_model(
    model,
    train_loader,
    val_loader,
    epochs,
    learning_rate,
    weight_decay,
    checkpoint_path,
    last_checkpoint_path,
    device,
    train_indices,
    val_indices,
    resume=True,
):
    model.to(device)

    # ======================================================
    # Loss
    # ======================================================

    criterion = LowLightLoss(
        wavelet_weight=0.05,
        ssim_weight=0.2,
    ).to(device)

    # ======================================================
    # Optimizer
    # ======================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # ======================================================
    # Scheduler
    # ======================================================

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6,
    )

    # ======================================================
    # AMP
    # ======================================================

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
    )

    # ======================================================
    # Checkpoint directory
    # ======================================================

    os.makedirs(
        os.path.dirname(checkpoint_path),
        exist_ok=True,
    )

    # ======================================================
    # Default state
    # ======================================================

    start_epoch = 0

    best_val_loss = float("inf")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_l1": [],
        "val_l1": [],
        "train_ssim": [],
        "val_ssim": [],
        "train_wavelet": [],
        "val_wavelet": [],
    }

    # ======================================================
    # Resume
    # ======================================================

    if (
        resume
        and os.path.isfile(last_checkpoint_path)
    ):
        (
            start_epoch,
            best_val_loss,
            history,
            saved_train_indices,
            saved_val_indices,
        ) = load_checkpoint(
            path=last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )

        # --------------------------------------------------
        # Make sure the dataset split has not changed.
        # --------------------------------------------------

        if saved_train_indices is not None:
            if list(saved_train_indices) != list(
                train_indices
            ):
                raise RuntimeError(
                    "Training dataset split differs "
                    "from the checkpoint."
                )

        if saved_val_indices is not None:
            if list(saved_val_indices) != list(
                val_indices
            ):
                raise RuntimeError(
                    "Validation dataset split differs "
                    "from the checkpoint."
                )

    elif resume:
        print(
            "No last checkpoint found."
        )

        print(
            "Starting training from epoch 1."
        )

    # ======================================================
    # Check whether training is complete
    # ======================================================

    if start_epoch >= epochs:
        print()
        print(
            f"Training is already complete "
            f"({start_epoch}/{epochs} epochs)."
        )

        return {
            "best_val_loss": best_val_loss,
            "history": history,
        }

    # ======================================================
    # Training loop
    # ======================================================

    for epoch in range(
        start_epoch,
        epochs,
    ):
        print()
        print(
            f"Epoch {epoch + 1}/{epochs}"
        )

        # ==================================================
        # Current LR
        # ==================================================

        current_lr = optimizer.param_groups[0][
            "lr"
        ]

        print(
            f"LR: {current_lr:.8f}"
        )

        # ==================================================
        # Train
        # ==================================================

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
        )

        # ==================================================
        # Validation
        # ==================================================

        val_metrics = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        # ==================================================
        # Print metrics
        # ==================================================

        print(
            "Train | "
            f"Loss: {train_metrics['loss']:.6f} | "
            f"L1: {train_metrics['l1']:.6f} | "
            f"SSIM: {train_metrics['ssim']:.4f} | "
            f"Wavelet: "
            f"{train_metrics['wavelet']:.6f}"
        )

        print(
            "Val   | "
            f"Loss: {val_metrics['loss']:.6f} | "
            f"L1: {val_metrics['l1']:.6f} | "
            f"SSIM: {val_metrics['ssim']:.4f} | "
            f"Wavelet: "
            f"{val_metrics['wavelet']:.6f}"
        )

        # ==================================================
        # Store history
        # ==================================================

        history["train_loss"].append(
            train_metrics["loss"]
        )

        history["val_loss"].append(
            val_metrics["loss"]
        )

        history["train_l1"].append(
            train_metrics["l1"]
        )

        history["val_l1"].append(
            val_metrics["l1"]
        )

        history["train_ssim"].append(
            train_metrics["ssim"]
        )

        history["val_ssim"].append(
            val_metrics["ssim"]
        )

        history["train_wavelet"].append(
            train_metrics["wavelet"]
        )

        history["val_wavelet"].append(
            val_metrics["wavelet"]
        )

        # ==================================================
        # Best model
        # ==================================================

        is_best = (
            val_metrics["loss"]
            < best_val_loss
        )

        if is_best:
            best_val_loss = val_metrics["loss"]

            torch.save(
                model.state_dict(),
                checkpoint_path,
            )

            print(
                "Saved best model "
                f"(validation loss: "
                f"{best_val_loss:.6f})"
            )

        # ==================================================
        # Scheduler
        # ==================================================

        scheduler.step()

        # ==================================================
        # Save resume checkpoint
        # ==================================================

        save_checkpoint(
            path=last_checkpoint_path,
            epoch=epoch + 1,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_val_loss=best_val_loss,
            history=history,
            train_indices=train_indices,
            val_indices=val_indices,
        )

        print(
            f"Saved checkpoint: "
            f"{last_checkpoint_path}"
        )

        # ==================================================
        # Save history
        # ==================================================

        torch.save(
            history,
            HISTORY_PATH,
        )

    # ======================================================
    # Finished
    # ======================================================

    print()
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Best validation loss: "
        f"{best_val_loss:.6f}"
    )

    print(
        f"Best model: "
        f"{checkpoint_path}"
    )

    print(
        f"Resume checkpoint: "
        f"{last_checkpoint_path}"
    )

    print("=" * 70)

    return {
        "best_val_loss": best_val_loss,
        "history": history,
    }


# ==========================================================
# Main
# ==========================================================


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train/resume IlluWaveMamba3"
        )
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from the last checkpoint."
        ),
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Ignore the existing checkpoint "
            "and start fresh."
        ),
    )

    args = parser.parse_args()

    # ======================================================
    # Resume mode
    # ======================================================

    if args.resume and args.no_resume:
        raise ValueError(
            "Use either --resume or "
            "--no-resume, not both."
        )

    # Default behaviour:
    #
    # Automatically resume if a checkpoint exists.

    resume = not args.no_resume

    # ======================================================
    # Reproducibility
    # ======================================================

    set_seed(SEED)

    # ======================================================
    # Device
    # ======================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Using device: {device}"
    )

    # ======================================================
    # Model
    # ======================================================

    model = IlluWaveMamba3(
        dim=MODEL_DIM,
        num_mamba_blocks=NUM_MAMBA_BLOCKS,
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Parameters: "
        f"{parameter_count:,}"
    )

    # ======================================================
    # Dataset
    # ======================================================

    (
        train_dataset,
        val_dataset,
        train_indices,
        val_indices,
    ) = create_datasets()

    # ======================================================
    # Data loaders
    # ======================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    # ======================================================
    # Train
    # ======================================================

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        checkpoint_path=BEST_CHECKPOINT_PATH,
        last_checkpoint_path=LAST_CHECKPOINT_PATH,
        device=device,
        train_indices=train_indices,
        val_indices=val_indices,
        resume=resume,
    )


# ==========================================================
# Entry point
# ==========================================================


if __name__ == "__main__":
    main()