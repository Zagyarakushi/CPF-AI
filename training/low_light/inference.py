import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.low_light.illuwavemamba3 import IlluWaveMamba3

device = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================
# Padding helper
# ==========================


def pad_to_multiple(x, multiple=8):

    _, _, h, w = x.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")  # left  # right  # top  # bottom

    return x, h, w


# ==========================
# Load model
# ==========================

model = IlluWaveMamba3(dim=64, num_mamba_blocks=2)


checkpoint = torch.load(
    "checkpoints/low_light/best_illuwavemamba3.pth", map_location=device
)


model.load_state_dict(checkpoint)


model.to(device)

model.eval()


# ==========================
# Load image
# ==========================

img = Image.open("dataset/Real_captured/Train/Low/low00536.png").convert("RGB")
# img = Image.open("dark.jpg").convert("RGB")

transform = transforms.ToTensor()


x = transform(img)


# BCHW

x = x.unsqueeze(0)


# ==========================
# Pad image
# ==========================

x, original_h, original_w = pad_to_multiple(x, multiple=8)


x = x.to(device)


# ==========================
# Inference
# ==========================

with torch.inference_mode():

    enhanced = model(x)


# ==========================
# Remove padding
# ==========================

enhanced = enhanced[:, :, :original_h, :original_w]


# ==========================
# Convert output
# ==========================

enhanced = torch.clamp(enhanced, 0, 1)


enhanced = enhanced.squeeze(0)


out = transforms.ToPILImage()(enhanced.cpu())


out.save("enhanced.png")


print("Saved enhanced.png")
