from torch.utils.data import DataLoader
import torch
from models.low_light.illuwavemamba3 import IlluWaveMamba3
from training.low_light.synthetic_dataset import SyntheticLowLightDataset
from training.low_light.train import train_model


def test_training(tmp_path):

    # ==================================================
    # Model
    # ==================================================

    model = IlluWaveMamba3(
        dim=32,
        num_mamba_blocks=2,
    )

    # ==================================================
    # Dataset
    # ==================================================

    train_dataset = SyntheticLowLightDataset(
        size=2,
        image_size=64,
        augment=False,
    )

    val_dataset = SyntheticLowLightDataset(
        size=2,
        image_size=64,
        augment=False,
    )

    # ==================================================
    # DataLoaders
    # ==================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
    )

    # ==================================================
    # Temporary checkpoint
    # ==================================================

    checkpoint = tmp_path / "test_model.pth"
    last_checkpoint = tmp_path / "last_test_model.pth"

    # ==================================================
    # Dataset indices
    # ==================================================

    train_indices = [0, 1]
    val_indices = [0, 1]

    # ==================================================
    # Train
    # ==================================================

    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=1,
        learning_rate=2e-4,
        weight_decay=1e-4,
        checkpoint_path=str(checkpoint),
        last_checkpoint_path=str(last_checkpoint),
        device=torch.device("cpu"),
        train_indices=train_indices,
        val_indices=val_indices,
        resume=False,
    )

    # ==================================================
    # Checks
    # ==================================================

    assert result["best_val_loss"] >= 0

    assert len(
        result["history"]["train_loss"]
    ) == 1

    assert len(
        result["history"]["val_loss"]
    ) == 1

    assert checkpoint.exists()

    assert last_checkpoint.exists()