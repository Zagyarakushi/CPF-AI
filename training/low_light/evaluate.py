import torch
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

from models.low_light.illuwavemamba3 import IlluWaveMamba3
from training.low_light.synthetic_dataset import SyntheticLowLightDataset

# ==========================
# Device
# ==========================

device = "cuda" if torch.cuda.is_available() else "cpu"


print(f"Using device: {device}")


# ==========================
# Model
# ==========================

model = IlluWaveMamba3(dim=32, num_mamba_blocks=2)


checkpoint_path = "checkpoints/low_light/" "best_illuwavemamba3.pth"


checkpoint = torch.load(checkpoint_path, map_location=device)


model.load_state_dict(checkpoint)


model.to(device)

model.eval()


print("Model loaded successfully")


# ==========================
# Dataset
# ==========================

# Replace this later with:
#
# dataset = LowLightDataset(
#     "dataset/SID/test/low",
#     "dataset/SID/test/high",
#     augment=False
# )


dataset = SyntheticLowLightDataset(size=5, image_size=256)


loader = DataLoader(dataset, batch_size=2, shuffle=False)


# ==========================
# Metrics
# ==========================

criterion = torch.nn.L1Loss()


psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)


ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)


total_l1 = 0.0
total_psnr = 0.0
total_ssim = 0.0


# ==========================
# Evaluation
# ==========================

with torch.inference_mode():

    for low, high in loader:

        low = low.to(device)

        high = high.to(device)

        # Forward pass

        output = model(low)

        # Keep output valid

        output = torch.clamp(output, 0, 1)

        # L1

        loss = criterion(output, high)

        # PSNR

        psnr = psnr_metric(output, high)

        # SSIM

        ssim = ssim_metric(output, high)

        total_l1 += loss.item()

        total_psnr += psnr.item()

        total_ssim += ssim.item()


# ==========================
# Final results
# ==========================

num_batches = len(loader)


avg_l1 = total_l1 / num_batches

avg_psnr = total_psnr / num_batches

avg_ssim = total_ssim / num_batches


print("\nEvaluation Results")
print("------------------")

print(f"L1 Loss : {avg_l1:.6f}")

print(f"PSNR    : {avg_psnr:.4f} dB")

print(f"SSIM    : {avg_ssim:.4f}")
