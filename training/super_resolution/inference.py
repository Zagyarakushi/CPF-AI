
import argparse
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms.functional as TF

from models.super_resolution.small_pid import (
    SmallPiDSuperResolution,
)


def load_model(checkpoint_path, device, scale_override=None):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    config = checkpoint.get("config", {})

    scale = (
        scale_override
        if scale_override is not None
        else config.get("scale", 2)
    )

    channels = config.get("channels", 24)
    blocks = config.get("blocks", 3)

    model = SmallPiDSuperResolution(
        scale=int(scale),
        channels=int(channels),
        num_blocks=int(blocks),
    ).to(device)

    state = checkpoint.get(
        "model_state_dict", checkpoint
    )

    model.load_state_dict(state)
    model.eval()

    return model, int(scale)


def main():
    parser = argparse.ArgumentParser(
        description="Run CPU super-resolution inference."
    )

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output",
        default="super_resolved.png",
    )
    parser.add_argument(
        "--scale",
        type=int,
        choices=[2, 3, 4],
        default=None,
    )

    args = parser.parse_args()

    device = torch.device("cpu")

    model, scale = load_model(
        args.checkpoint,
        device,
        args.scale,
    )

    image = Image.open(args.input).convert("RGB")
    tensor = TF.to_tensor(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        result = model(tensor).squeeze(0).cpu()

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    TF.to_pil_image(result).save(output_path)

    print(f"Input:  {args.input}")
    print(f"Output: {output_path}")
    print(f"Scale:  {scale}x")
    print(
        f"Size:   {image.width}x{image.height} -> "
        f"{image.width * scale}x{image.height * scale}"
    )


if __name__ == "__main__":
    main()
