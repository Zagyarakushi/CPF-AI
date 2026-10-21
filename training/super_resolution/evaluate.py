import torch

from models.super_resolution.pid import PiDSR


def test_pid_output_shape():

    model = PiDSR(
        dimension=32,
        heads=4,
        transformer_layers=2,
        local_blocks=1,
        scale=2,
    )

    lr = torch.randn(
        2,
        3,
        32,
        32,
    )

    hr = torch.randn(
        2,
        3,
        64,
        64,
    )

    timestep = torch.rand(2)

    output = model(
        hr,
        lr,
        timestep,
    )

    assert output.shape == (
        2,
        3,
        64,
        64,
    )


def test_pid_backward():

    model = PiDSR(
        dimension=32,
        heads=4,
        transformer_layers=2,
        local_blocks=1,
        scale=2,
    )

    lr = torch.randn(
        1,
        3,
        16,
        16,
    )

    noisy_hr = torch.randn(
        1,
        3,
        32,
        32,
    )

    timestep = torch.rand(1)

    output = model(
        noisy_hr,
        lr,
        timestep,
    )

    loss = output.mean()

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