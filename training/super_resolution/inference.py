import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image

from models.super_resolution.small_pid import (
    PiDSuperResolution,
)


# ==========================================================
# Configuration
# ==========================================================

SCALE = 2

# This should match the patch size used during training.
PATCH_SIZE = 4

# This should match the LR patch size used during training.
TILE_SIZE = 64

# Overlap between neighbouring LR tiles.
# 16 means neighbouring tiles overlap by 16 pixels.
OVERLAP = 16

# Number of flow-matching sampling steps.
SAMPLING_STEPS = 20

# Model configuration.
MODEL_DIM = 32
NUM_TRANSFORMER_BLOCKS = 2
NUM_LOCAL_BLOCKS = 1
NUM_HEADS = 4

CHECKPOINT_PATH = (
    "checkpoints/super_resolution/"
    "best_pid.pth"
)

OUTPUT_PATH = (
    "outputs/super_resolution/"
    "output.png"
)


# ==========================================================
# Device
# ==========================================================


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ==========================================================
# Load image
# ==========================================================


def load_image(path):
    image = Image.open(
        path
    ).convert("RGB")

    return image


# ==========================================================
# Image -> tensor
# ==========================================================


def image_to_tensor(image):
    """
    Convert PIL image to:

        [1, 3, H, W]

    with values in [0, 1].
    """

    tensor = (
        torch.from_numpy(
            __import__("numpy").array(
                image
            )
        )
        .float()
        / 255.0
    )

    tensor = tensor.permute(
        2,
        0,
        1,
    )

    tensor = tensor.unsqueeze(
        0
    )

    return tensor


# ==========================================================
# Tensor -> image
# ==========================================================


def tensor_to_image(tensor):
    """
    Convert:

        [1, 3, H, W]

    into a PIL image.
    """

    tensor = torch.clamp(
        tensor,
        0.0,
        1.0,
    )

    tensor = tensor.squeeze(
        0
    )

    tensor = (
        tensor
        .permute(
            1,
            2,
            0,
        )
        .cpu()
        .numpy()
    )

    tensor = (
        tensor * 255.0
    ).round().astype(
        "uint8"
    )

    return Image.fromarray(
        tensor
    )


# ==========================================================
# Calculate tile positions
# ==========================================================


def calculate_positions(
    length,
    tile_size,
    overlap,
):
    """
    Generate tile start positions.

    Example:

        length = 200
        tile_size = 64
        overlap = 16

    gives approximately:

        0
        48
        96
        136
    """

    if length <= tile_size:

        return [0]

    stride = (
        tile_size
        - overlap
    )

    positions = []

    position = 0

    while True:

        positions.append(
            position
        )

        if (
            position
            + tile_size
            >= length
        ):
            break

        position += stride

        if (
            position
            + tile_size
            > length
        ):
            position = (
                length
                - tile_size
            )

    # Remove duplicates.

    return list(
        dict.fromkeys(
            positions
        )
    )


# ==========================================================
# Pad image
# ==========================================================


def pad_image(
    image,
    tile_size,
):
    """
    Pad an image so its dimensions are
    at least tile_size and suitable for
    tiled processing.

    Reflection padding is used because it
    usually produces more natural boundaries
    than zero padding.
    """

    _, _, height, width = (
        image.shape
    )

    target_height = max(
        height,
        tile_size,
    )

    target_width = max(
        width,
        tile_size,
    )

    pad_height = (
        target_height
        - height
    )

    pad_width = (
        target_width
        - width
    )

    if (
        pad_height == 0
        and pad_width == 0
    ):
        return image

    # F.pad with reflect requires
    # padding to be smaller than the
    # corresponding input dimension.

    if (
        height <= pad_height
        or width <= pad_width
    ):

        # Fall back to replication
        # for very small images.

        return F.pad(
            image,
            (
                0,
                pad_width,
                0,
                pad_height,
            ),
            mode="replicate",
        )

    return F.pad(
        image,
        (
            0,
            pad_width,
            0,
            pad_height,
        ),
        mode="reflect",
    )


# ==========================================================
# Tiled inference
# ==========================================================


@torch.no_grad()
def tiled_super_resolution(
    model,
    image,
    device,
    tile_size=64,
    overlap=16,
    scale=2,
):
    """
    Run super-resolution one tile at a time.

    Input:

        [1, 3, H, W]

    Output:

        [1, 3, H*scale, W*scale]
    """

    original_height = (
        image.shape[-2]
    )

    original_width = (
        image.shape[-1]
    )

    # ------------------------------------------------------
    # Pad input
    # ------------------------------------------------------

    image = pad_image(
        image,
        tile_size,
    )

    padded_height = (
        image.shape[-2]
    )

    padded_width = (
        image.shape[-1]
    )

    # ------------------------------------------------------
    # Tile positions
    # ------------------------------------------------------

    y_positions = calculate_positions(
        padded_height,
        tile_size,
        overlap,
    )

    x_positions = calculate_positions(
        padded_width,
        tile_size,
        overlap,
    )

    total_tiles = (
        len(y_positions)
        * len(x_positions)
    )

    print(
        f"Input size: "
        f"{original_width}x"
        f"{original_height}"
    )

    print(
        f"Padded size: "
        f"{padded_width}x"
        f"{padded_height}"
    )

    print(
        f"Tile size: "
        f"{tile_size}x"
        f"{tile_size}"
    )

    print(
        f"Overlap: "
        f"{overlap}px"
    )

    print(
        f"Tiles: "
        f"{total_tiles}"
    )

    print(
        f"Output size: "
        f"{original_width * scale}x"
        f"{original_height * scale}"
    )

    # ------------------------------------------------------
    # Allocate output
    # ------------------------------------------------------

    output = torch.zeros(
        (
            1,
            3,
            padded_height * scale,
            padded_width * scale,
        ),
        device=device,
    )

    # Weight map is used to blend
    # overlapping tiles.

    weight = torch.zeros(
        (
            1,
            1,
            padded_height * scale,
            padded_width * scale,
        ),
        device=device,
    )

    # ------------------------------------------------------
    # Process tiles
    # ------------------------------------------------------

    tile_number = 0

    for y in y_positions:

        for x in x_positions:

            tile_number += 1

            print(
                f"Processing tile "
                f"{tile_number}/"
                f"{total_tiles} "
                f"({x}, {y})..."
            )

            # ----------------------------------------------
            # Extract LR tile
            # ----------------------------------------------

            tile = image[
                :,
                :,
                y : y + tile_size,
                x : x + tile_size,
            ]

            tile = tile.to(
                device,
                non_blocking=True,
            )

            # ----------------------------------------------
            # Run model
            # ----------------------------------------------

            result = model(
                tile
            )

            # ----------------------------------------------
            # Output coordinates
            # ----------------------------------------------

            output_y = (
                y * scale
            )

            output_x = (
                x * scale
            )

            output_height = (
                tile_size * scale
            )

            output_width = (
                tile_size * scale
            )

            # ----------------------------------------------
            # Blend tile into output
            # ----------------------------------------------

            output[
                :,
                :,
                output_y : output_y
                + output_height,
                output_x : output_x
                + output_width,
            ] += result

            weight[
                :,
                :,
                output_y : output_y
                + output_height,
                output_x : output_x
                + output_width,
            ] += 1.0

            # ----------------------------------------------
            # Release tile
            # ----------------------------------------------

            del tile
            del result

            if device.type == "cuda":

                torch.cuda.empty_cache()

    # ------------------------------------------------------
    # Average overlapping regions
    # ------------------------------------------------------

    output = (
        output
        / weight.clamp_min(1.0)
    )

    # ------------------------------------------------------
    # Remove padding
    # ------------------------------------------------------

    output = output[
        :,
        :,
        : original_height * scale,
        : original_width * scale,
    ]

    return output


# ==========================================================
# Load model
# ==========================================================


def load_model(
    checkpoint_path,
    device,
):
    print(
        "Creating model..."
    )

    model = PiDSuperResolution(
        dim=MODEL_DIM,
        num_transformer_blocks=(
            NUM_TRANSFORMER_BLOCKS
        ),
        num_local_blocks=(
            NUM_LOCAL_BLOCKS
        ),
        heads=NUM_HEADS,
        scale=SCALE,
        patch_size=PATCH_SIZE,
        sampling_steps=SAMPLING_STEPS,
    )

    print(
        f"Loading checkpoint: "
        f"{checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    # ------------------------------------------------------
    # Support either:
    #
    #   torch.save(model.state_dict())
    #
    # or:
    #
    #   torch.save({"model_state_dict": ...})
    # ------------------------------------------------------

    if isinstance(
        checkpoint,
        dict,
    ) and "model_state_dict" in checkpoint:

        state_dict = (
            checkpoint[
                "model_state_dict"
            ]
        )

    elif isinstance(
        checkpoint,
        dict,
    ) and "model" in checkpoint:

        state_dict = (
            checkpoint[
                "model"
            ]
        )

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model = model.to(
        device
    )

    model.eval()

    print(
        "Model loaded."
    )

    return model


# ==========================================================
# Main
# ==========================================================


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Tiled inference for the "
            "small PiD-style "
            "super-resolution model."
        )
    )

    parser.add_argument(
        "input",
        help="Input image.",
    )

    parser.add_argument(
        "-o",
        "--output",
        default=OUTPUT_PATH,
        help="Output image.",
    )

    parser.add_argument(
        "--checkpoint",
        default=CHECKPOINT_PATH,
        help="Model checkpoint.",
    )

    parser.add_argument(
        "--tile-size",
        type=int,
        default=TILE_SIZE,
        help="LR tile size.",
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=OVERLAP,
        help="LR tile overlap.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=SAMPLING_STEPS,
        help="Flow sampling steps.",
    )

    args = parser.parse_args()

    # ------------------------------------------------------
    # Validate arguments
    # ------------------------------------------------------

    if args.tile_size <= 0:

        raise ValueError(
            "tile-size must be greater than zero."
        )

    if args.overlap < 0:

        raise ValueError(
            "overlap cannot be negative."
        )

    if args.overlap >= args.tile_size:

        raise ValueError(
            "overlap must be smaller "
            "than tile-size."
        )

    if (
        args.tile_size
        % PATCH_SIZE
        != 0
    ):

        raise ValueError(
            "tile-size must be divisible "
            "by PATCH_SIZE."
        )

    # ------------------------------------------------------
    # Device
    # ------------------------------------------------------

    device = get_device()

    print(
        f"Using device: {device}"
    )

    # ------------------------------------------------------
    # Load model
    # ------------------------------------------------------

    model = load_model(
        args.checkpoint,
        device,
    )

    # ------------------------------------------------------
    # Load image
    # ------------------------------------------------------

    print(
        f"Loading image: "
        f"{args.input}"
    )

    image = load_image(
        args.input
    )

    print(
        f"Original image: "
        f"{image.width}x"
        f"{image.height}"
    )

    image_tensor = (
        image_to_tensor(
            image
        )
    )

    # ------------------------------------------------------
    # Run tiled inference
    # ------------------------------------------------------

    output = tiled_super_resolution(
        model=model,
        image=image_tensor,
        device=device,
        tile_size=args.tile_size,
        overlap=args.overlap,
        scale=SCALE,
    )

    # ------------------------------------------------------
    # Convert output to PIL
    # ------------------------------------------------------

    output_image = (
        tensor_to_image(
            output
        )
    )

    # ------------------------------------------------------
    # Create output directory
    # ------------------------------------------------------

    output_directory = (
        os.path.dirname(
            args.output
        )
    )

    if output_directory:

        os.makedirs(
            output_directory,
            exist_ok=True,
        )

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    output_image.save(
        args.output
    )

    print(
        f"Saved output to: "
        f"{args.output}"
    )


if __name__ == "__main__":

    main()