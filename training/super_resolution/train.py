
import argparse
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from PIL import Image, ImageOps
import torchvision.transforms.functional as TF

from models.super_resolution.small_pid import (
    SmallPiDSuperResolution,
)


IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp",
    ".webp", ".tif", ".tiff",
}


def find_images(root):
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(
            f"Dataset path does not exist: {root}"
        )

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


class SRDataset(Dataset):
    """Generate LR/HR training pairs from HR source images."""

    def __init__(
        self,
        paths,
        patch_size=64,
        scale=2,
        augment=True,
        samples_per_image=8,
    ):
        self.paths = list(paths)
        self.patch_size = patch_size
        self.scale = scale
        self.hr_patch = patch_size * scale
        self.augment = augment
        self.samples_per_image = samples_per_image

        if not self.paths:
            raise ValueError("Dataset contains no images.")

    def __len__(self):
        return len(self.paths) * self.samples_per_image

    def __getitem__(self, index):
        path = self.paths[index % len(self.paths)]

        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                f"Could not read image {path}: {exc}"
            ) from exc

        # Enlarge small source images when necessary.
        minimum = self.hr_patch

        if image.width < minimum or image.height < minimum:
            ratio = max(
                minimum / image.width,
                minimum / image.height,
            )

            new_size = (
                math.ceil(image.width * ratio),
                math.ceil(image.height * ratio),
            )

            image = image.resize(
                new_size,
                Image.Resampling.LANCZOS,
            )

        # Random crop in high-resolution space.
        max_x = image.width - self.hr_patch
        max_y = image.height - self.hr_patch

        left = random.randint(0, max_x)
        top = random.randint(0, max_y)

        image = image.crop((
            left,
            top,
            left + self.hr_patch,
            top + self.hr_patch,
        ))

        # Geometric augmentations preserve image quality.
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)

            if random.random() < 0.5:
                image = ImageOps.flip(image)

            rotations = random.randrange(4)

            if rotations:
                image = image.rotate(
                    90 * rotations,
                    expand=False,
                )

        # HR target in [0, 1].
        high = TF.to_tensor(image)

        # Generate LR input from the same HR crop.
        low = TF.resize(
            high,
            [self.patch_size, self.patch_size],
            interpolation=TF.InterpolationMode.BICUBIC,
            antialias=True,
        )

        return low, high


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_items = 0

    for low, high in loader:
        low = low.to(device)
        high = high.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            prediction = model(low)
            loss = criterion(prediction, high)

            if training:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        batch_size = low.shape[0]
        total_loss += loss.item() * batch_size
        total_items += batch_size

    return total_loss / max(total_items, 1)


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    best_loss,
    args,
):
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_loss": best_loss,
            "config": {
                "scale": args.scale,
                "channels": args.channels,
                "blocks": args.blocks,
            },
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train a compact PiD-style SR model."
    )

    parser.add_argument("--data", required=True)
    parser.add_argument(
        "--output",
        default="checkpoints/super_resolution/small_pid_sr_best.pth",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--scale", type=int, choices=[2, 3, 4], default=2)
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--samples-per-image", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    if args.patch_size < 8:
        parser.error("patch-size must be at least 8")

    if args.samples_per_image < 1:
        parser.error("samples-per-image must be positive")

    if not 0.0 <= args.val_split < 1.0:
        parser.error("val-split must be in [0, 1)")

    set_seed(args.seed)

    # Explicitly run on CPU.
    device = torch.device("cpu")

    torch.set_num_threads(
        max(1, min(4, torch.get_num_threads()))
    )

    print(f"Device: {device}")

    paths = find_images(args.data)

    if not paths:
        raise RuntimeError(
            f"No supported images found under {args.data}"
        )

    print(f"Found {len(paths)} images")

    # Split by source image, not by generated crop.
    shuffled = list(paths)
    random.Random(args.seed).shuffle(shuffled)

    if len(shuffled) > 1 and args.val_split > 0:
        val_count = max(
            1,
            round(len(shuffled) * args.val_split),
        )
        val_count = min(val_count, len(shuffled) - 1)

        val_paths = shuffled[:val_count]
        train_paths = shuffled[val_count:]
    else:
        train_paths = shuffled
        val_paths = []

        if args.val_split > 0:
            print(
                "Warning: only one source image; "
                "validation is disabled."
            )

    train_ds = SRDataset(
        train_paths,
        patch_size=args.patch_size,
        scale=args.scale,
        augment=True,
        samples_per_image=args.samples_per_image,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=False,
    )

    val_loader = None

    if val_paths:
        val_ds = SRDataset(
            val_paths,
            patch_size=args.patch_size,
            scale=args.scale,
            augment=False,
            samples_per_image=max(
                1, args.samples_per_image // 2
            ),
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=False,
        )

    model = SmallPiDSuperResolution(
        scale=args.scale,
        channels=args.channels,
        num_blocks=args.blocks,
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Parameters: {parameter_count:,}")

    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    start_epoch = 1
    best_loss = float("inf")

    if args.resume:
        checkpoint = torch.load(
            args.resume,
            map_location=device,
        )

        model.load_state_dict(
            checkpoint.get(
                "model_state_dict", checkpoint
            )
        )

        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        start_epoch = checkpoint.get("epoch", 0) + 1
        best_loss = checkpoint.get(
            "best_loss", float("inf")
        )

        print(f"Resumed from {args.resume}")

    output_path = Path(args.output)

    last_path = output_path.with_name(
        output_path.stem + "_last.pth"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )

        if val_loader is not None:
            with torch.no_grad():
                val_loss = run_epoch(
                    model,
                    val_loader,
                    criterion,
                    device,
                )
        else:
            val_loss = train_loss

        scheduler.step()

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train L1: {train_loss:.6f} | "
            f"val L1: {val_loss:.6f} | "
            f"lr: {scheduler.get_last_lr()[0]:.2e}"
        )

        save_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            best_loss,
            args,
        )

        if val_loss < best_loss:
            best_loss = val_loss

            save_checkpoint(
                output_path,
                model,
                optimizer,
                epoch,
                best_loss,
                args,
            )

            print(f"Saved best model: {output_path}")

    print(f"Finished. Best model: {output_path}")


if __name__ == "__main__":
    main()
