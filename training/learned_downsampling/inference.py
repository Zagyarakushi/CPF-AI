
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from models.learned_downsampling.model import (
    JointDownsamplingSR,
)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a learned low-resolution image."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output",
        default="output/learned_low.png",
    )
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    config = checkpoint.get("config", {})

    model = JointDownsamplingSR(
        down_channels=config.get("down_channels", 16),
        down_blocks=config.get("down_blocks", 2),
        sr_channels=config.get("sr_channels", 24),
        sr_blocks=config.get("sr_blocks", 3),
        residual_limit=config.get("residual_limit", 0.1),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image = Image.open(args.input).convert("RGB")
    width, height = image.size
    high = TF.to_tensor(image).unsqueeze(0)

    # Pad odd dimensions for exact 2x downsampling.
    if width % 2 or height % 2:
        high = F.pad(
            high,
            (0, width % 2, 0, height % 2),
            mode="replicate",
        )

    with torch.inference_mode():
        low, _ = model(high)

    # Save only the learned low-resolution image.
    low_image = low.squeeze(0).cpu().clamp(0, 1)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    TF.to_pil_image(low_image).save(output_path)

    print(f"Input:  {width}x{height}")
    print(f"Output: {low_image.shape[-1]}x{low_image.shape[-2]}")
    print(f"Saved:  {output_path}")


if __name__ == "__main__":
    main()
