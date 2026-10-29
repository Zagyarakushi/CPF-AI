
import torch


class FlowMatching:
    """
    Conditional flow-matching utilities.

    Interpolation path:
        x_t = (1-t) * clean + t * noise

    Target velocity:
        dx/dt = noise - clean
    """

    def sample_time(self, batch_size, device):
        return torch.rand(batch_size, device=device)

    def create_noisy_image(self, clean, noise, timestep):
        timestep = timestep.reshape(-1, 1, 1, 1)

        return (1.0 - timestep) * clean + timestep * noise

    def target_velocity(self, clean, noise):
        return noise - clean

    @torch.no_grad()
    def sample(self, model, condition, output_shape, steps=100):
        device = condition.device
        batch_size = output_shape[0]

        # Start at t=1 with Gaussian noise.
        image = torch.randn(
            output_shape,
            device=device,
            dtype=condition.dtype,
        )

        timesteps = torch.linspace(
            1.0,
            0.0,
            steps + 1,
            device=device,
            dtype=condition.dtype,
        )

        for i in range(steps):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            dt = t_next - t

            t_batch = t.expand(batch_size)
            t_next_batch = t_next.expand(batch_size)

            # First velocity estimate.
            velocity_1 = model.forward_diffusion(
                image, condition, t_batch
            )

            # Euler prediction.
            predicted_image = image + dt * velocity_1

            # Second velocity estimate.
            velocity_2 = model.forward_diffusion(
                predicted_image, condition, t_next_batch
            )

            # Heun correction.
            image = image + (dt * 0.5) * (
                velocity_1 + velocity_2
            )

        return image
