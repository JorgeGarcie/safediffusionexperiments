"""Diffusion Policy for Dubins Car action chunk generation.

Implements DDPM with a residual MLP noise prediction network.
Conditions on full 17-dim observation (state + goal + obstacles).
Generates horizon-length action chunks [v, omega] via iterative denoising.
"""

import torch
import torch.nn as nn
import numpy as np
import math
from typing import Optional, Tuple

from config import ACTION_CLAMP


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal positional embedding for diffusion timesteps.

    Args:
        timesteps: (B,) integer timesteps
        dim: embedding dimension
    Returns:
        (B, dim) embeddings
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / half
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResidualBlock(nn.Module):
    """Residual MLP block with LayerNorm."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class NoiseNet(nn.Module):
    """Residual MLP noise prediction network.

    Input: 17-dim obs + H*2 flattened noisy actions + 64-dim timestep embedding
    Output: H*2 predicted noise
    """

    def __init__(
        self,
        obs_dim: int = 17,
        action_dim: int = 2,
        horizon: int = 16,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        time_embed_dim: int = 64,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.time_embed_dim = time_embed_dim
        flat_action_dim = action_dim * horizon

        # Input projection
        input_dim = obs_dim + flat_action_dim + time_embed_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
        )

        # Residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_blocks)
        ])

        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, flat_action_dim),
        )

    def forward(self, obs: torch.Tensor, noisy_actions: torch.Tensor,
                timestep_embed: torch.Tensor) -> torch.Tensor:
        """Predict noise.

        Args:
            obs: (B, obs_dim)
            noisy_actions: (B, H*action_dim)
            timestep_embed: (B, time_embed_dim)
        Returns:
            predicted_noise: (B, H*action_dim)
        """
        x = torch.cat([obs, noisy_actions, timestep_embed], dim=-1)
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.output_proj(h)


class DiffusionPolicy(nn.Module):
    """DDPM-based diffusion policy for action chunk generation.

    Linear beta schedule from beta_start to beta_end over T steps.
    Supports both DDPM and DDIM sampling.
    """

    def __init__(
        self,
        obs_dim: int = 17,
        action_dim: int = 2,
        horizon: int = 16,
        num_diffusion_steps: int = 100,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.T = num_diffusion_steps
        self.flat_action_dim = action_dim * horizon

        # Noise prediction network
        self.noise_net = NoiseNet(
            obs_dim=obs_dim,
            action_dim=action_dim,
            horizon=horizon,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )

        # Noise schedule
        betas = torch.linspace(beta_start, beta_end, num_diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod",
                             torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        # Posterior variance for DDPM sampling
        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_var)
        self.register_buffer("posterior_log_variance",
                             torch.log(torch.clamp(posterior_var, min=1e-20)))

        # Action normalization stats (set during training)
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Normalize actions to roughly [-1, 1]."""
        return (actions - self.action_mean) / (self.action_std + 1e-8)

    def denormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Denormalize actions back to original scale."""
        return actions * (self.action_std + 1e-8) + self.action_mean

    def set_action_stats(self, mean: torch.Tensor, std: torch.Tensor):
        """Set action normalization statistics from training data."""
        self.action_mean.copy_(mean)
        self.action_std.copy_(std)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion: add noise to clean actions.

        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_ab = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_1mab = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)

        return sqrt_ab * x0 + sqrt_1mab * noise

    def forward(self, obs: torch.Tensor, actions: torch.Tensor,
                t: Optional[torch.Tensor] = None):
        """Training forward pass: predict noise from noisy actions.

        Args:
            obs: (B, obs_dim) observations
            actions: (B, H, action_dim) clean action chunks
            t: (B,) diffusion timesteps (sampled randomly if None)
        Returns:
            loss: MSE noise prediction loss
            noise_pred: (B, H*action_dim) predicted noise
            noise: (B, H*action_dim) actual noise
        """
        B = obs.shape[0]
        device = obs.device

        # Flatten and normalize actions
        actions_flat = actions.reshape(B, -1)  # (B, H*action_dim)
        actions_norm = self.normalize_actions(
            actions_flat.reshape(B, self.horizon, self.action_dim)
        ).reshape(B, -1)

        # Sample random timesteps
        if t is None:
            t = torch.randint(0, self.T, (B,), device=device)

        # Sample noise and corrupt actions
        noise = torch.randn_like(actions_norm)
        noisy_actions = self.q_sample(actions_norm, t, noise)

        # Predict noise
        t_embed = sinusoidal_embedding(t, self.noise_net.time_embed_dim)
        noise_pred = self.noise_net(obs, noisy_actions, t_embed)

        # MSE loss
        loss = nn.functional.mse_loss(noise_pred, noise)

        return loss, noise_pred, noise

    @torch.no_grad()
    def sample_ddpm(self, obs: torch.Tensor,
                    return_intermediates: bool = False) -> torch.Tensor:
        """Generate action chunks via DDPM reverse process.

        Args:
            obs: (B, obs_dim)
            return_intermediates: if True, return all intermediate x_t
        Returns:
            actions: (B, H, action_dim) denormalized actions
        """
        B = obs.shape[0]
        device = obs.device

        # Start from pure noise
        x = torch.randn(B, self.flat_action_dim, device=device)
        intermediates = [x] if return_intermediates else None

        for t in reversed(range(self.T)):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_embed = sinusoidal_embedding(t_batch, self.noise_net.time_embed_dim)

            # Predict noise
            noise_pred = self.noise_net(obs, x, t_embed)

            # DDPM update
            alpha = self.alphas[t]
            alpha_bar = self.alphas_cumprod[t]
            beta = self.betas[t]

            # Mean
            mean = self.sqrt_recip_alphas[t] * (
                x - beta / self.sqrt_one_minus_alphas_cumprod[t] * noise_pred
            )

            if t > 0:
                noise = torch.randn_like(x)
                sigma = torch.sqrt(self.posterior_variance[t])
                x = mean + sigma * noise
            else:
                x = mean

            if return_intermediates:
                intermediates.append(x)

        # Denormalize and reshape
        actions = x.reshape(B, self.horizon, self.action_dim)
        actions = self.denormalize_actions(actions)

        if return_intermediates:
            return actions, intermediates
        return actions

    @torch.no_grad()
    def sample_ddim(self, obs: torch.Tensor, num_steps: int = 20,
                    eta: float = 0.0) -> torch.Tensor:
        """Generate action chunks via DDIM (faster sampling).

        Args:
            obs: (B, obs_dim)
            num_steps: number of denoising steps (< T)
            eta: stochasticity (0 = deterministic DDIM, 1 = DDPM)
        Returns:
            actions: (B, H, action_dim)
        """
        B = obs.shape[0]
        device = obs.device

        # Subsequence of timesteps
        step_size = self.T // num_steps
        timesteps = list(range(0, self.T, step_size))[::-1]

        x = torch.randn(B, self.flat_action_dim, device=device)

        for i, t in enumerate(timesteps):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_embed = sinusoidal_embedding(t_batch, self.noise_net.time_embed_dim)

            noise_pred = self.noise_net(obs, x, t_embed)

            # Predicted x0
            alpha_bar = self.alphas_cumprod[t]
            x0_pred = (x - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
            x0_pred = torch.clamp(x0_pred, -ACTION_CLAMP, ACTION_CLAMP)  # stability

            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_bar_prev = self.alphas_cumprod[t_prev]
            else:
                alpha_bar_prev = torch.tensor(1.0, device=device)

            # DDIM update
            sigma = eta * torch.sqrt(
                (1 - alpha_bar_prev) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_prev)
            )
            dir_xt = torch.sqrt(1 - alpha_bar_prev - sigma**2) * noise_pred
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt

            if sigma > 0:
                x = x + sigma * torch.randn_like(x)

        actions = x.reshape(B, self.horizon, self.action_dim)
        actions = self.denormalize_actions(actions)
        return actions

    def sample(self, obs: torch.Tensor, use_ddim: bool = False,
               ddim_steps: int = 20) -> torch.Tensor:
        """Convenience method: sample actions given observation.

        Args:
            obs: (B, obs_dim) or (obs_dim,) single observation
        Returns:
            actions: (B, H, action_dim)
        """
        single = (obs.dim() == 1)
        if single:
            obs = obs.unsqueeze(0)

        if use_ddim:
            actions = self.sample_ddim(obs, num_steps=ddim_steps)
        else:
            actions = self.sample_ddpm(obs)

        if single:
            actions = actions.squeeze(0)
        return actions

    def sample_with_grad(self, obs: torch.Tensor) -> Tuple[torch.Tensor, list]:
        """Sample actions WITH gradient tracking (for classifier guidance).

        Returns actions and list of (x_t, noise_pred, t) at each step.
        """
        B = obs.shape[0]
        device = obs.device

        x = torch.randn(B, self.flat_action_dim, device=device)
        x.requires_grad_(True)

        step_info = []

        for t in reversed(range(self.T)):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_embed = sinusoidal_embedding(t_batch, self.noise_net.time_embed_dim)

            noise_pred = self.noise_net(obs, x, t_embed)

            step_info.append((x.clone(), noise_pred.clone(), t))

            alpha = self.alphas[t]
            beta = self.betas[t]

            mean = self.sqrt_recip_alphas[t] * (
                x - beta / self.sqrt_one_minus_alphas_cumprod[t] * noise_pred
            )

            if t > 0:
                noise = torch.randn_like(x)
                sigma = torch.sqrt(self.posterior_variance[t])
                x = mean + sigma * noise
            else:
                x = mean

            x = x.detach().requires_grad_(True)

        actions = x.reshape(B, self.horizon, self.action_dim)
        actions = self.denormalize_actions(actions)
        return actions, step_info

    def predict_x0(self, x_t: torch.Tensor, noise_pred: torch.Tensor,
                   t: int) -> torch.Tensor:
        """Tweedie's formula: estimate clean x_0 from x_t and predicted noise.

        x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_bar_t)
        """
        alpha_bar = self.alphas_cumprod[t]
        return (x_t - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
