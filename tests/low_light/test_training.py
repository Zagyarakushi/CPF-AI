import torch
from torch.utils.data import DataLoader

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

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    best_checkpoint = checkpoint_dir / "best_test_model.pth"
    last_checkpoint = checkpoint_dir / "last_test_model.pth"
    history_path = checkpoint_dir / "training_history.pth"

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
        checkpoint_path=str(best_checkpoint),
        last_checkpoint_path=str(last_checkpoint),
        history_path=str(history_path),
        device=torch.device("cpu"),
        train_indices=train_indices,
        val_indices=val_indices,
        resume=False,
    )

    # ==================================================
    # Checks
    # ==================================================

    assert result["best_val_loss"] >= 0

    assert len(result["history"]["train_loss"]) == 1

    assert len(result["history"]["val_loss"]) == 1

    assert best_checkpoint.exists()

    assert last_checkpoint.exists()

    assert history_path.exists()
