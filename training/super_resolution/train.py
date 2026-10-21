
import argparse
import os
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from models.super_resolution.pid_sr import PiDSuperResolution
from training.super_resolution.preprocessor import SuperResolutionDataset


def loss_fn(pred, target):
    # Robust pixel reconstruction.
    pixel = torch.sqrt((pred - target).square() + 1e-6).mean()

    # Encourage edges and fine structure to match the target.
    pred_dx = pred[..., 1:] - pred[..., :-1]
    true_dx = target[..., 1:] - target[..., :-1]

    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    true_dy = target[..., 1:, :] - target[..., :-1, :]

    edge = F.l1_loss(pred_dx, true_dx) + F.l1_loss(pred_dy, true_dy)

    return pixel + 0.1 * edge


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    count = 0

    for low, high in loader:
        low = low.to(device)
        high = high.to(device)

        pred = model(low)
        loss = loss_fn(pred, high)
        mse = F.mse_loss(pred, high)

        n = low.size(0)
        total_loss += loss.item() * n
        total_mse += mse.item() * n
        count += n

    model.train()

    mse = total_mse / max(count, 1)
    psnr = 99.0 if mse < 1e-10 else -10.0 * torch.log10(
        torch.tensor(mse)
    ).item()

    return total_loss / max(count, 1), psnr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="checkpoints/pid_sr")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    os.makedirs(args.output, exist_ok=True)

    dataset = SuperResolutionDataset(
        root_dir=args.data,
        patch_size=args.patch_size,
        scale=args.scale,
        augment=True,
    )

    if len(dataset) < 2:
        raise ValueError("Provide at least two training images.")

    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size

    train_ds, val_ds = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = PiDSuperResolution(scale=args.scale).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_psnr = float("-inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for low, high in train_loader:
            low = low.to(device, non_blocking=True)
            high = high.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                pred = model(low)
                loss = loss_fn(pred, high)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * low.size(0)
            seen += low.size(0)

        scheduler.step()
        val_loss, val_psnr = validate(model, val_loader, device)
        train_loss = running_loss / max(seen, 1)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train={train_loss:.5f} | "
            f"val={val_loss:.5f} | "
            f"PSNR={val_psnr:.2f} dB"
        )

        checkpoint = {
            "model": model.state_dict(),
            "scale": args.scale,
            "epoch": epoch,
            "val_psnr": val_psnr,
        }

        torch.save(
            checkpoint,
            os.path.join(args.output, "last.pth"),
        )

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(
                checkpoint,
                os.path.join(args.output, "best.pth"),
            )


if __name__ == "__main__":
    main()
