import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.low_light.illuwavemamba3 import IlluWaveMamba3


device = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================
# Noise
# ==========================

def add_noise(image, strength=0.25):
    """
    Randomly add either speckle or salt-and-pepper noise.

    image:
        C x H x W tensor in [0, 1]

    strength:
        Noise strength from 0.0 to 1.0
    """

    strength = max(0.0, min(1.0, strength))

    # Randomly choose one noise type
    noise_type = ["speckle", "salt_pepper"][
        torch.randint(0, 2, (1,)).item()
    ]

    if noise_type == "speckle":

        sigma = 0.50 * strength

        noise = torch.randn_like(image) * sigma

        image = image + image * noise

    elif noise_type == "salt_pepper":

        # One decision per pixel, shared across RGB channels
        mask = torch.rand(
            image.shape[1:],
            device=image.device
        )

        salt_mask = mask < (strength / 2)

        pepper_mask = (
            (mask >= strength / 2) &
            (mask < strength)
        )

        salt_mask = salt_mask.unsqueeze(0)
        pepper_mask = pepper_mask.unsqueeze(0)

        image = torch.where(
            salt_mask,
            torch.ones_like(image),
            image
        )

        image = torch.where(
            pepper_mask,
            torch.zeros_like(image),
            image
        )

    image = torch.clamp(image, 0, 1)

    return image, noise_type


# ==========================
# Padding helper
# ==========================

def pad_to_multiple(x, multiple=8):

    _, _, h, w = x.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    x = F.pad(
        x,
        (0, pad_w, 0, pad_h),
        mode="reflect"
    )

    return x, h, w


# ==========================
# Load model
# ==========================

model = IlluWaveMamba3(
    dim=64,
    num_mamba_blocks=2
)

checkpoint = torch.load(
    "checkpoints/denoising/best_illuwavemamba3.pth",
    map_location=device
)

model.load_state_dict(checkpoint)

model.to(device)
model.eval()


# ==========================
# Load image
# ==========================

img = Image.open(
    "NOISY_SRGB_010.PNG"
).convert("RGB")

img = img.resize((600, 400))

transform = transforms.ToTensor()

x = transform(img)


# ==========================
# Add noise
# ==========================

x, noise_type = add_noise(
    x,
    strength=0.25
)

print(f"Added {noise_type} noise")

# ==========================
# Save actual training-style input
# ==========================

actual_input = transforms.ToPILImage()(x)

actual_input.save("actual_input.png")

print("Saved original.png")
print("Saved actual_input.png")

# ==========================
# BCHW
# ==========================

x = x.unsqueeze(0)


# ==========================
# Pad image
# ==========================

x, original_h, original_w = pad_to_multiple(
    x,
    multiple=8
)

x = x.to(device)


# ==========================
# Inference
# ==========================

with torch.inference_mode():

    enhanced = model(x)


# ==========================
# Remove padding
# ==========================

enhanced = enhanced[
    :,
    :,
    :original_h,
    :original_w
]


# ==========================
# Convert output
# ==========================

enhanced = torch.clamp(
    enhanced,
    0,
    1
)

enhanced = enhanced.squeeze(0)

out = transforms.ToPILImage()(
    enhanced.cpu()
)

out.save("enhanced3.png")

print("Saved enhanced.png")