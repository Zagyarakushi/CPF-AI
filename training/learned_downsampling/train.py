
import argparse
import random
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from PIL import Image, ImageOps
import torchvision.transforms.functional as TF

from models.learned_downsampling.model import (
    JointDownsamplingSR,
)


EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp",
    ".webp", ".tif", ".tiff",
}


def find_images(root):
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(f"Dataset not found: {root}")

    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


class HighResolutionDataset(Dataset):
    def __init__(
        self,
        paths,
        lr_patch=48,
        augment=True,
        samples_per_image=8,
    ):
        self.paths = list(paths)
        self.hr_patch = lr_patch * 2
        self.augment = augment
        self.samples_per_image = samples_per_image

        if not self.paths:
            raise ValueError("No training images supplied")

    def __len__(self):
        return len(self.paths) * self.samples_per_image

    def __getitem__(self, index):
        path = self.paths[index % len(self.paths)]

        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"Failed to load {path}: {exc}") from exc

        size = self.hr_patch

        if image.width < size or image.height < size:
            factor = max(
                size / image.width,
                size / image.height,
            )
            image = image.resize(
                (
                    math.ceil(image.width * factor),
                    math.ceil(image.height * factor),
                ),
                Image.Resampling.LANCZOS,
            )

        x = random.randint(0, image.width - size)
        y = random.randint(0, image.height - size)

        image = image.crop((x, y, x + size, y + size))

        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.5:
                image = ImageOps.flip(image)

            turns = random.randrange(4)
            if turns:
                image = image.rotate(90 * turns)

        return TF.to_tensor(image)


def total_variation(image):
    vertical = (
        image[:, :, 1:, :] - image[:, :, :-1, :]
    ).abs().mean()

    horizontal = (
        image[:, :, :, 1:] - image[:, :, :, :-1]
    ).abs().mean()

    return vertical + horizontal


def compute_losses(
    model,
    high,
    reconstruction_weight=1.0,
    bicubic_weight=0.1,
    smoothness_weight=0.001,
):
    low, reconstructed = model(high)

    # Primary objective: reconstruct the original HR image.
    reconstruction_loss = F.l1_loss(reconstructed, high)

    # Keep the learned degradation close to bicubic initially.
    bicubic = F.interpolate(
        high,
        size=low.shape[-2:],
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)

    bicubic_loss = F.l1_loss(low, bicubic)

    # Discourage high-frequency pixel noise in the LR output.
    smoothness_loss = total_variation(low)

    total = (
        reconstruction_weight * reconstruction_loss
        + bicubic_weight * bicubic_loss
        + smoothness_weight * smoothness_loss
    )

    metrics = {
        "total": total.detach().item(),
        "reconstruction": reconstruction_loss.detach().item(),
        "bicubic": bicubic_loss.detach().item(),
        "smoothness": smoothness_loss.detach().item(),
    }

    return total, metrics


def run_epoch(
    model,
    loader,
    optimizer=None,
    bicubic_weight=0.1,
    smoothness_weight=0.001,
):
    training = optimizer is not None
    model.train(training)

    totals = {
        "total": 0.0,
        "reconstruction": 0.0,
        "bicubic": 0.0,
        "smoothness": 0.0,
    }
    count = 0

    for high in loader:
        high = high.to("cpu")

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            loss, metrics = compute_losses(
                model,
                high,
                bicubic_weight=bicubic_weight,
                smoothness_weight=smoothness_weight,
            )

            if training:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

        batch = high.shape[0]
        count += batch

        for key in totals:
            totals[key] += metrics[key] * batch

    return {
        key: value / max(count, 1)
        for key, value in totals.items()
    }


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_loss,
    args,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_loss": best_loss,
            "config": {
                "down_channels": args.down_channels,
                "down_blocks": args.down_blocks,
                "sr_channels": args.sr_channels,
                "sr_blocks": args.sr_blocks,
                "residual_limit": args.residual_limit,
            },
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--output",
        default="checkpoints/learned_downsampling/joint_downsampling_best.pth",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr-patch", type=int, default=48)
    parser.add_argument("--samples-per-image", type=int, default=8)
    parser.add_argument("--down-channels", type=int, default=16)
    parser.add_argument("--down-blocks", type=int, default=2)
    parser.add_argument("--sr-channels", type=int, default=24)
    parser.add_argument("--sr-blocks", type=int, default=3)
    parser.add_argument("--residual-limit", type=float, default=0.1)
    parser.add_argument("--bicubic-weight", type=float, default=0.1)
    parser.add_argument("--smoothness-weight", type=float, default=0.001)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if args.lr_patch < 8:
        parser.error("lr-patch must be at least 8")
    if args.samples_per_image < 1:
        parser.error("samples-per-image must be positive")
    if not 0 <= args.val_split < 1:
        parser.error("val-split must be in [0, 1)")
    if args.residual_limit <= 0:
        parser.error("residual-limit must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(
        max(1, min(4, torch.get_num_threads()))
    )

    paths = find_images(args.data)

    if not paths:
        raise RuntimeError(f"No images found in {args.data}")

    print(f"CPU training; found {len(paths)} source images")

    shuffled = list(paths)
    random.Random(args.seed).shuffle(shuffled)

    if len(shuffled) > 1 and args.val_split > 0:
        n_val = max(1, round(len(shuffled) * args.val_split))
        n_val = min(n_val, len(shuffled) - 1)
        val_paths = shuffled[:n_val]
        train_paths = shuffled[n_val:]
    else:
        train_paths, val_paths = shuffled, []
        print("Warning: validation split unavailable; using training loss.")

    train_ds = HighResolutionDataset(
        train_paths,
        lr_patch=args.lr_patch,
        augment=True,
        samples_per_image=args.samples_per_image,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
    )

    val_loader = None

    if val_paths:
        val_ds = HighResolutionDataset(
            val_paths,
            lr_patch=args.lr_patch,
            augment=False,
            samples_per_image=max(1, args.samples_per_image // 2),
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
        )

    model = JointDownsamplingSR(
        down_channels=args.down_channels,
        down_blocks=args.down_blocks,
        sr_channels=args.sr_channels,
        sr_blocks=args.sr_blocks,
        residual_limit=args.residual_limit,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=2e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    start_epoch = 1
    best_loss = float("inf")

    if args.resume:
        checkpoint = torch.load(
            args.resume, map_location="cpu"
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        start_epoch = checkpoint.get("epoch", 0) + 1
        best_loss = checkpoint.get(
            "best_loss", float("inf")
        )

        # Restore scheduler position for a resumed run.
        for _ in range(start_epoch - 1):
            scheduler.step()

        print(f"Resuming at epoch {start_epoch}")

    output = Path(args.output)
    last_output = output.with_name(
        output.stem + "_last.pth"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            args.bicubic_weight,
            args.smoothness_weight,
        )

        if val_loader is not None:
            with torch.no_grad():
                val_metrics = run_epoch(
                    model,
                    val_loader,
                    None,
                    args.bicubic_weight,
                    args.smoothness_weight,
                )
        else:
            val_metrics = train_metrics

        scheduler.step()

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train recon={train_metrics['reconstruction']:.5f} "
            f"val recon={val_metrics['reconstruction']:.5f} | "
            f"val total={val_metrics['total']:.5f}"
        )

        save_checkpoint(
            last_output,
            model,
            optimizer,
            epoch,
            best_loss,
            args,
        )

        if val_metrics["total"] < best_loss:
            best_loss = val_metrics["total"]

            save_checkpoint(
                output,
                model,
                optimizer,
                epoch,
                best_loss,
                args,
            )

            print(f"Saved best checkpoint to {output}")

    print(f"Training complete: {output}")


if __name__ == "__main__":
    main()
