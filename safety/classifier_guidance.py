"""Classifier guidance for safe diffusion policy.

At each denoising step, estimate clean trajectory via Tweedie's formula,
evaluate safety value function, and add gradient-based correction to steer
away from unsafe regions.

Method A from the plan: modifies the DDPM reverse process directly.
"""

import torch
import torch.nn as nn
from typing import Optional

from models.diffusion_policy import DiffusionPolicy, sinusoidal_embedding
from models.deepreach_value import MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory


class ClassifierGuidance:
    """Safety-guided diffusion sampling via classifier guidance.

    At each denoising step k:
    1. Estimate clean trajectory via Tweedie's formula
    2. Forward-rollout to get predicted states
    3. Evaluate V_total at each predicted state
    4. Compute gradient of V w.r.t. x_k
    5. Modified step: x_{k-1} = DDPM_step(x_k) + lambda * sqrt(1-alpha_bar) * grad_V
    """

    def __init__(
        self,
        diffusion_policy: DiffusionPolicy,
        value_fn: MultiObstacleValue,
        guidance_scale: float = 1.0,
        dt: float = 0.05,
        time_horizon: float = 1.0,
        guide_start_step: Optional[int] = None,
    ):
        self.policy = diffusion_policy
        self.value_fn = value_fn
        self.guidance_scale = guidance_scale
        self.dt = dt
        self.time_horizon = time_horizon
        # Only apply guidance in last N steps (None = all steps)
        self.guide_start_step = guide_start_step

    @torch.enable_grad()
    def _compute_safety_gradient(
        self,
        x0_pred: torch.Tensor,
        x_t: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gradient of safety value w.r.t. x_t.

        Args:
            x0_pred: (B, H*action_dim) predicted clean actions (normalized)
            x_t: (B, H*action_dim) current noisy actions (requires grad)
            robot_state: (B, 3) current robot state
            obstacle_positions: (B, N, 2) obstacle positions
        Returns:
            grad: (B, H*action_dim) gradient to add to denoising step
        """
        B = x0_pred.shape[0]
        H = self.policy.horizon
        action_dim = self.policy.action_dim

        # Denormalize predicted actions
        actions_pred = x0_pred.reshape(B, H, action_dim)
        actions_denorm = self.policy.denormalize_actions(actions_pred)

        # Clamp to valid action range
        actions_denorm = torch.clamp(actions_denorm, -1.5, 1.5)

        # Forward rollout
        trajectory = forward_rollout(robot_state, actions_denorm, dt=self.dt)

        # Evaluate safety
        values, min_val = evaluate_safety_along_trajectory(
            trajectory, obstacle_positions, self.value_fn,
            time_horizon=self.time_horizon, dt=self.dt
        )

        # We want to maximize min_val (push away from unsafe),
        # so gradient is d(min_val)/d(x_t) — but we compute via
        # sum of values weighted by how unsafe they are
        # Use soft-min for differentiability
        temperature = 0.1
        weights = torch.softmax(-values / temperature, dim=1)  # (B, H+1)
        weighted_value = (weights * values).sum(dim=1)  # (B,)

        # Compute gradient w.r.t. x_t
        grad = torch.autograd.grad(
            weighted_value.sum(), x_t, retain_graph=False
        )[0]

        return grad

    def sample(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        use_ddim: bool = True,
        ddim_steps: int = 20,
    ) -> torch.Tensor:
        """Generate safety-guided action chunks.

        Args:
            obs: (B, obs_dim) full observation
            robot_state: (B, 3) current [x, y, theta]
            obstacle_positions: (B, N, 2) or (N, 2) obstacle positions
            use_ddim: use DDIM (faster) instead of DDPM
            ddim_steps: number of DDIM steps
        Returns:
            actions: (B, H, action_dim) safe action chunks
        """
        if use_ddim:
            return self._sample_ddim_guided(obs, robot_state, obstacle_positions,
                                            ddim_steps)
        else:
            return self._sample_ddpm_guided(obs, robot_state, obstacle_positions)

    def _sample_ddim_guided(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        num_steps: int = 20,
    ) -> torch.Tensor:
        """DDIM-based guided sampling (much faster than DDPM)."""
        B = obs.shape[0]
        device = obs.device
        policy = self.policy

        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)

        step_size = policy.T // num_steps
        timesteps = list(range(0, policy.T, step_size))[::-1]

        x = torch.randn(B, policy.flat_action_dim, device=device)

        for i, t in enumerate(timesteps):
            x = x.detach().requires_grad_(True)

            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_embed = sinusoidal_embedding(t_batch, policy.noise_net.time_embed_dim)

            noise_pred = policy.noise_net(obs, x, t_embed)

            alpha_bar = policy.alphas_cumprod[t]
            x0_pred = (x - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
            x0_pred = torch.clamp(x0_pred, -3.0, 3.0)

            # Safety guidance
            should_guide = True
            if self.guide_start_step is not None:
                should_guide = (t <= self.guide_start_step)

            guidance_offset = torch.zeros_like(x)
            if should_guide and self.guidance_scale > 0:
                try:
                    safety_grad = self._compute_safety_gradient(
                        x0_pred, x, robot_state, obstacle_positions
                    )
                    scale = self.guidance_scale * torch.sqrt(1 - alpha_bar)
                    guidance_offset = scale * safety_grad
                except RuntimeError:
                    pass

            # DDIM step
            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_bar_prev = policy.alphas_cumprod[t_prev]
            else:
                alpha_bar_prev = torch.tensor(1.0, device=device)

            dir_xt = torch.sqrt(1 - alpha_bar_prev) * noise_pred
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt + guidance_offset

        x = x.detach()
        actions = x.reshape(B, policy.horizon, policy.action_dim)
        actions = policy.denormalize_actions(actions)
        return actions

    def _sample_ddpm_guided(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Full DDPM guided sampling (slower but potentially higher quality)."""
        B = obs.shape[0]
        device = obs.device
        policy = self.policy

        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)

        x = torch.randn(B, policy.flat_action_dim, device=device)

        for t in reversed(range(policy.T)):
            x = x.detach().requires_grad_(True)

            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_embed = sinusoidal_embedding(t_batch, policy.noise_net.time_embed_dim)

            noise_pred = policy.noise_net(obs, x, t_embed)

            x0_pred = policy.predict_x0(x, noise_pred, t)
            x0_pred = torch.clamp(x0_pred, -3.0, 3.0)

            alpha = policy.alphas[t]
            beta = policy.betas[t]
            mean = policy.sqrt_recip_alphas[t] * (
                x - beta / policy.sqrt_one_minus_alphas_cumprod[t] * noise_pred
            )

            should_guide = True
            if self.guide_start_step is not None:
                should_guide = (t <= self.guide_start_step)

            if should_guide and self.guidance_scale > 0:
                try:
                    safety_grad = self._compute_safety_gradient(
                        x0_pred, x, robot_state, obstacle_positions
                    )
                    scale = self.guidance_scale * policy.sqrt_one_minus_alphas_cumprod[t]
                    mean = mean + scale * safety_grad
                except RuntimeError:
                    pass

            if t > 0:
                noise = torch.randn_like(x)
                sigma = torch.sqrt(policy.posterior_variance[t])
                x = mean + sigma * noise
            else:
                x = mean

        x = x.detach()
        actions = x.reshape(B, policy.horizon, policy.action_dim)
        actions = policy.denormalize_actions(actions)
        return actions
