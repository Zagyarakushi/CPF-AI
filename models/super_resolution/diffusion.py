import torch


class FlowMatching:
    """
    Basic conditional flow-matching utilities.

    The interpolation path is:

        x_t = (1-t) * clean + t * noise

    Therefore:

        dx/dt = noise - clean
    """

    # ======================================================
    # Sample timestep
    # ======================================================

    def sample_time(
        self,
        batch_size,
        device,
    ):

        return torch.rand(
            batch_size,
            device=device,
        )

    # ======================================================
    # Create noisy image
    # ======================================================

    def create_noisy_image(
        self,
        clean,
        noise,
        timestep,
    ):

        timestep = timestep.reshape(
            -1,
            1,
            1,
            1,
        )

        return (
            (1.0 - timestep)
            * clean
            + timestep
            * noise
        )

    # ======================================================
    # Target velocity
    # ======================================================

    def target_velocity(
        self,
        clean,
        noise,
    ):

        return (
            noise - clean
        )

    # ======================================================
    # Sampling
    # ======================================================

    @torch.no_grad()
    def sample(
        self,
        model,
        condition,
        output_shape,
        steps=20,
    ):
        """
        Start from Gaussian noise at t=1 and
        integrate the learned velocity backwards
        toward t=0.
        """

        device = (
            condition.device
        )

        image = torch.randn(
            output_shape,
            device=device,
        )

        timesteps = torch.linspace(
            1.0,
            0.0,
            steps + 1,
            device=device,
        )

        for index in range(
            steps
        ):

            timestep = (
                timesteps[index]
            )

            next_timestep = (
                timesteps[index + 1]
            )

            batch_size = (
                output_shape[0]
            )

            timestep_batch = (
                torch.full(
                    (
                        batch_size,
                    ),
                    timestep,
                    device=device,
                )
            )

            velocity = (
                model.forward_diffusion(
                    image,
                    condition,
                    timestep_batch,
                )
            )

            dt = (
                next_timestep
                - timestep
            )

            image = (
                image
                + dt * velocity
            )

        return image