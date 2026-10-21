import torch

from models.super_resolution.small_pid import (
    PiDSuperResolution,
)


def test_pid_diffusion_shape():

    model = PiDSuperResolution(
        dim=32,
        num_transformer_blocks=2,
        num_local_blocks=1,
        heads=4,
        scale=2,
        patch_size=4,
    )

    low = torch.randn(
        2,
        3,
        32,
        32,
    )

    high = torch.randn(
        2,
        3,
        64,
        64,
    )

    timestep = torch.rand(
        2
    )

    output = model.forward_diffusion(
        high,
        low,
        timestep,
    )

    assert output.shape == (
        2,
        3,
        64,
        64,
    )


def test_pid_public_interface():

    model = PiDSuperResolution(
        dim=16,
        num_transformer_blocks=1,
        num_local_blocks=1,
        heads=4,
        scale=2,
        patch_size=4,
        sampling_steps=2,
    )

    low = torch.randn(
        1,
        3,
        16,
        16,
    )

    output = model(
        low
    )

    assert output.shape == (
        1,
        3,
        32,
        32,
    )


def test_pid_backward():

    model = PiDSuperResolution(
        dim=16,
        num_transformer_blocks=1,
        num_local_blocks=1,
        heads=4,
        scale=2,
        patch_size=4,
    )

    low = torch.randn(
        1,
        3,
        16,
        16,
    )

    high = torch.randn(
        1,
        3,
        32,
        32,
    )

    timestep = torch.rand(
        1
    )

    prediction = model.forward_diffusion(
        high,
        low,
        timestep,
    )

    loss = prediction.mean()

    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert any(
        gradient is not None
        for gradient in gradients
    )