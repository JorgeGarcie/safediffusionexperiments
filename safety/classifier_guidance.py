"""Classifier guidance for safe diffusion policy.

At each denoising step, estimate clean trajectory via Tweedie's formula,
evaluate safety value function, and project x0_pred toward safety via
direct gradient in clean action space.

Key design choices (informed by SafeDiffuser / Constrained Diffusers):
  - Gradient is computed w.r.t. x0_pred directly, NOT through the noise
    network. This gives a clean, meaningful gradient.
  - Guidance is only applied in the last few denoising steps, when the
    trajectory estimate is actually meaningful (early steps are noise).
"""

import torch
from typing import Optional

from models.diffusion_policy import DiffusionPolicy, sinusoidal_embedding
from models.deepreach_value import MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory, soft_min_safety
from config import DUBINS_DT, ACTION_CLAMP


class ClassifierGuidance:
    """Safety-guided diffusion sampling via per-step x0 projection.

    At each denoising step k (in the last few steps only):
    1. Estimate clean trajectory x0_pred via Tweedie's formula
    2. Detach x0_pred from the noise network
    3. Compute dV/d(x0_pred) — direct gradient, no noise net
    4. Shift x0_pred toward safety: x0_safe = x0_pred + scale * grad
    5. Use x0_safe in the DDIM step
    """

    def __init__(
        self,
        diffusion_policy: DiffusionPolicy,
        value_fn: MultiObstacleValue,
        guidance_scale: float = 1.0,
        dt: float = DUBINS_DT,
        time_horizon: float = 1.0,
        guide_start_step: Optional[int] = 25,
    ):
        self.policy = diffusion_policy
        self.value_fn = value_fn
        self.guidance_scale = guidance_scale
        self.dt = dt
        self.time_horizon = time_horizon
        # Only apply guidance when diffusion timestep t <= this value.
        # For 20 DDIM steps over [95,90,...,5,0], guide_start_step=25
        # means we guide for t in {25,20,15,10,5,0} — the last 6 steps.
        self.guide_start_step = guide_start_step

    @torch.enable_grad()
    def _compute_x0_safety_gradient(
        self,
        x0_pred: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        obstacle_velocities: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute gradient of safety value w.r.t. x0_pred directly.

        This detaches x0_pred from the noise network so the gradient
        only flows through: x0 -> denormalize -> rollout -> V.
        Much cleaner signal than backpropping through the noise net.

        Args:
            x0_pred: (B, H*action_dim) predicted clean actions (normalized)
            robot_state: (B, 3) current robot state
            obstacle_positions: (B, N, 2) obstacle positions
            obstacle_velocities: (B, N, 2) obstacle velocities (optional)
        Returns:
            grad: (B, H*action_dim) gradient of V w.r.t. x0_pred
        """
        B = x0_pred.shape[0]
        H = self.policy.horizon
        action_dim = self.policy.action_dim

        # Detach from noise network, make differentiable w.r.t. x0 only
        x0 = x0_pred.detach().requires_grad_(True)

        # Denormalize predicted actions
        actions_pred = x0.reshape(B, H, action_dim)
        actions_denorm = self.policy.denormalize_actions(actions_pred)

        # Clamp to valid Dubins action range (no in-place ops — preserves autograd)
        v_clamped = torch.clamp(actions_denorm[..., 0], 0.0, 1.0)
        w_clamped = torch.clamp(actions_denorm[..., 1], -1.0, 1.0)
        actions_clamped = torch.stack([v_clamped, w_clamped], dim=-1)

        # Forward rollout
        trajectory = forward_rollout(robot_state, actions_clamped, dt=self.dt)

        # Evaluate safety (with predicted obstacle motion)
        values, min_val = evaluate_safety_along_trajectory(
            trajectory, obstacle_positions, self.value_fn,
            time_horizon=self.time_horizon, dt=self.dt,
            obstacle_velocities=obstacle_velocities,
        )

        # Soft-min over future waypoints only — t=0 is the initial state,
        # which actions cannot change. Including it starves the gradient.
        weighted_value = soft_min_safety(values[:, 1:])  # (B,)

        # Gradient w.r.t. x0 directly — clean signal
        grad = torch.autograd.grad(
            weighted_value.sum(), x0, retain_graph=False
        )[0]

        # Normalize gradient to unit norm — prevents overshooting when
        # close to obstacles (large grad) and undercorrecting when far
        grad_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return grad / grad_norm

    def sample(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        obstacle_velocities: torch.Tensor = None,
        use_ddim: bool = True,
        ddim_steps: int = 20,
    ) -> torch.Tensor:
        """Generate safety-guided action chunks.

        Args:
            obs: (B, obs_dim) full observation
            robot_state: (B, 3) current [x, y, theta]
            obstacle_positions: (B, N, 2) or (N, 2) obstacle positions
            obstacle_velocities: (B, N, 2) or (N, 2) obstacle velocities (optional)
            use_ddim: use DDIM (faster) instead of DDPM
            ddim_steps: number of DDIM steps
        Returns:
            actions: (B, H, action_dim) safe action chunks
        """
        if use_ddim:
            return self._sample_ddim_guided(obs, robot_state, obstacle_positions,
                                            ddim_steps, obstacle_velocities)
        else:
            return self._sample_ddpm_guided(obs, robot_state, obstacle_positions,
                                            obstacle_velocities)

    def _sample_ddim_guided(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        num_steps: int = 20,
        obstacle_velocities: torch.Tensor = None,
    ) -> torch.Tensor:
        """DDIM-based guided sampling with direct x0 projection."""
        B = obs.shape[0]
        device = obs.device
        policy = self.policy

        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)

        step_size = policy.T // num_steps
        timesteps = list(range(0, policy.T, step_size))[::-1]

        x = torch.randn(B, policy.flat_action_dim, device=device)

        for i, t in enumerate(timesteps):
            with torch.no_grad():
                t_batch = torch.full((B,), t, device=device, dtype=torch.long)
                t_embed = sinusoidal_embedding(t_batch, policy.noise_net.time_embed_dim)

                noise_pred = policy.noise_net(obs, x, t_embed)

                alpha_bar = policy.alphas_cumprod[t]
                x0_pred = (x - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
                x0_pred = torch.clamp(x0_pred, -ACTION_CLAMP, ACTION_CLAMP)

            # Safety guidance: project x0_pred toward safety
            should_guide = True
            if self.guide_start_step is not None:
                should_guide = (t <= self.guide_start_step)

            x0_safe = x0_pred
            if should_guide and self.guidance_scale > 0:
                try:
                    grad_x0 = self._compute_x0_safety_gradient(
                        x0_pred, robot_state, obstacle_positions,
                        obstacle_velocities,
                    )
                    x0_safe = x0_pred + self.guidance_scale * grad_x0
                    x0_safe = torch.clamp(x0_safe, -ACTION_CLAMP, ACTION_CLAMP)
                except RuntimeError:
                    pass

            # DDIM step using (possibly projected) x0
            with torch.no_grad():
                if i < len(timesteps) - 1:
                    t_prev = timesteps[i + 1]
                    alpha_bar_prev = policy.alphas_cumprod[t_prev]
                else:
                    alpha_bar_prev = torch.tensor(1.0, device=device)

                dir_xt = torch.sqrt(1 - alpha_bar_prev) * noise_pred
                x = torch.sqrt(alpha_bar_prev) * x0_safe + dir_xt

        actions = x.reshape(B, policy.horizon, policy.action_dim)
        actions = policy.denormalize_actions(actions)
        return actions

    def _sample_ddpm_guided(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        obstacle_velocities: torch.Tensor = None,
    ) -> torch.Tensor:
        """Full DDPM guided sampling with direct x0 projection."""
        B = obs.shape[0]
        device = obs.device
        policy = self.policy

        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)

        x = torch.randn(B, policy.flat_action_dim, device=device)

        for t in reversed(range(policy.T)):
            with torch.no_grad():
                t_batch = torch.full((B,), t, device=device, dtype=torch.long)
                t_embed = sinusoidal_embedding(t_batch, policy.noise_net.time_embed_dim)

                noise_pred = policy.noise_net(obs, x, t_embed)

                x0_pred = policy.predict_x0(x, noise_pred, t)
                x0_pred = torch.clamp(x0_pred, -ACTION_CLAMP, ACTION_CLAMP)

            # Safety guidance on x0
            should_guide = True
            if self.guide_start_step is not None:
                should_guide = (t <= self.guide_start_step)

            x0_safe = x0_pred
            if should_guide and self.guidance_scale > 0:
                try:
                    grad_x0 = self._compute_x0_safety_gradient(
                        x0_pred, robot_state, obstacle_positions,
                        obstacle_velocities,
                    )
                    x0_safe = x0_pred + self.guidance_scale * grad_x0
                    x0_safe = torch.clamp(x0_safe, -ACTION_CLAMP, ACTION_CLAMP)
                except RuntimeError:
                    pass

            # DDPM step using (possibly projected) x0
            with torch.no_grad():
                alpha = policy.alphas[t]
                beta = policy.betas[t]
                # Recompute noise_pred consistent with x0_safe
                # mean = (1/sqrt(alpha)) * (x_t - beta/sqrt(1-alpha_bar) * eps)
                # But we can also express the mean via x0_safe:
                alpha_bar = policy.alphas_cumprod[t]
                if t > 0:
                    alpha_bar_prev = policy.alphas_cumprod[t - 1]
                else:
                    alpha_bar_prev = torch.tensor(1.0, device=device)
                # Posterior mean using x0_safe
                coeff_x0 = torch.sqrt(alpha_bar_prev) * beta / (1 - alpha_bar)
                coeff_xt = torch.sqrt(alpha) * (1 - alpha_bar_prev) / (1 - alpha_bar)
                mean = coeff_x0 * x0_safe + coeff_xt * x

                if t > 0:
                    noise = torch.randn_like(x)
                    sigma = torch.sqrt(policy.posterior_variance[t])
                    x = mean + sigma * noise
                else:
                    x = mean

        actions = x.reshape(B, policy.horizon, policy.action_dim)
        actions = policy.denormalize_actions(actions)
        return actions
