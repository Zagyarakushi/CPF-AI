import os

import torch

from models.low_light.illuwavemamba3 import IlluWaveMamba3
from training.low_light.synthetic_dataset import SyntheticLowLightDataset

# ==========================================================
# Train one epoch
# ==========================================================


def train_one_epoch(model, dataloader, optimizer, criterion, device):

    model.train()

    running_loss = 0.0

    for low, high in dataloader:

        low = low.to(device)
        high = high.to(device)

        optimizer.zero_grad()

        output = model(low)

        loss = criterion(output, high)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)


# ==========================================================
# Validation
# ==========================================================


def validate(model, dataloader, criterion, device):

    model.eval()

    running_loss = 0.0

    with torch.no_grad():

        for low, high in dataloader:

            low = low.to(device)
            high = high.to(device)

            output = model(low)

            loss = criterion(output, high)

            running_loss += loss.item()

    return running_loss / len(dataloader)


# ==========================================================
# Full training pipeline
# ==========================================================


def train_model(
    model,
    train_loader,
    val_loader,
    epochs=5,
    learning_rate=2e-4,
    weight_decay=1e-4,
    checkpoint_path="checkpoints/low_light/best_illuwavemamba3.pth",
    device=None,
):

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)

    criterion = torch.nn.L1Loss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    best_val_loss = float("inf")

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)

        val_loss = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)

        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch+1}/{epochs} "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(model.state_dict(), checkpoint_path)

            print("Saved best model")

    return {"best_val_loss": best_val_loss, "history": history}


# ==========================================================
# Normal script execution
# ==========================================================


def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = IlluWaveMamba3(dim=32, num_mamba_blocks=2)

    train_dataset = SyntheticLowLightDataset(size=20, image_size=256)

    val_dataset = SyntheticLowLightDataset(size=5, image_size=256)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=True
    )

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=2, shuffle=False)

    train_model(model, train_loader, val_loader, epochs=5, device=device)


if __name__ == "__main__":
    main()
