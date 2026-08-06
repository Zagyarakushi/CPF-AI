from torch.utils.data import DataLoader

from models.low_light.illuwavemamba3 import IlluWaveMamba3
from training.low_light.synthetic_dataset import SyntheticLowLightDataset
from training.low_light.train import train_model


def test_training(tmp_path):

    # Create real model
    model = IlluWaveMamba3(dim=32, num_mamba_blocks=2)

    # Create real synthetic dataset
    train_dataset = SyntheticLowLightDataset(size=2, image_size=64, augment=False)

    val_dataset = SyntheticLowLightDataset(size=2, image_size=64, augment=False)

    # Real dataloaders
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)

    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # Temporary checkpoint location
    checkpoint = tmp_path / "test_model.pth"

    # Run real training pipeline
    result = train_model(
        model,
        train_loader,
        val_loader,
        epochs=1,
        checkpoint_path=str(checkpoint),
        device="cpu",
    )

    # Checks
    assert result["best_val_loss"] >= 0

    assert len(result["history"]["train_loss"]) == 1

    assert len(result["history"]["val_loss"]) == 1

    assert checkpoint.exists()
