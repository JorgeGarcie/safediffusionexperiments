"""Constrained reverse sampling with Augmented Lagrangian Method.

Path B (main contribution): Replace classifier guidance with ALM-based
constrained optimization inside the DDIM loop. Dual variable lambda gives
the constraint *memory* across denoising steps. HJ reachability V(x,t)
serves as the constraint function AND post-hoc verifier.

Layered safety architecture:
  1. In-loop: ALM constrained sampling (corrections accumulate via lambda)
  2. Post-loop: HJ verification — check V along final trajectory
  3. Fallback: If V < 0 anywhere, apply SafetyProjection

Based on: Constrained Diffusers (Zhang et al. 2025), with HJ value function
as constraint (not generic differentiable function) and layered fallback.
"""

import torch
from typing import Optional, Tuple

from models.diffusion_policy import DiffusionPolicy, sinusoidal_embedding
from models.deepreach_value import MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory
from safety.projection import SafetyProjection
from config import DUBINS_DT, ACTION_CLAMP, SOFTMIN_TEMPERATURE


class ConstrainedSampler:
    """ALM-based constrained diffusion sampling with HJ reachability.

    At each DDIM step:
      1. Predict x0 via Tweedie
      2. Forward-rollout x0 to get states
      3. Evaluate constraint: g(x0) = max(0, -V(states, t))  (g > 0 = violation)
      4. Compute ALM gradient: nabla_{x0}[lambda*g + (rho/2)*g^2]
      5. Project: x0_proj = x0_pred + alpha * gradient
      6. Update dual: lambda = max(0, lambda + rho * g(x0_proj))
      7. Use x0_proj in DDIM step

    After denoising: verify V, apply projection fallback if needed.
    """

    def __init__(
        self,
        policy: DiffusionPolicy,
        value_fn: MultiObstacleValue,
        rho: float = 1.0,
        alpha: float = 0.5,
        dt: float = DUBINS_DT,
        time_horizon: float = 1.0,
        guide_start_step: Optional[int] = 25,
        projection: Optional[SafetyProjection] = None,
        safety_margin: float = 0.0,
    ):
        self.policy = policy
        self.value_fn = value_fn
        self.rho = rho
        self.alpha = alpha
        self.dt = dt
        self.time_horizon = time_horizon
        self.guide_start_step = guide_start_step
        self.projection = projection
        self.safety_margin = safety_margin

    @torch.enable_grad()
    def _compute_alm_gradient(
        self,
        x0_pred: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        lam: torch.Tensor,
        obstacle_velocities: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute ALM gradient and constraint violation.

        The constraint is g(x0) = max(0, margin - V(states, t)) >= 0.
        V > margin means safe, so g > 0 means violation.

        ALM objective: L = lambda * g + (rho/2) * g^2
        We want to minimize L, so we step x0 in direction -grad_L,
        but since increasing V decreases g, we ascend on V effectively.

        Args:
            x0_pred: (B, flat_action_dim) predicted clean actions (normalized)
            robot_state: (B, 3)
            obstacle_positions: (B, N, 2)
            lam: (B,) current dual variable
            obstacle_velocities: (B, N, 2) optional
        Returns:
            grad: (B, flat_action_dim) gradient direction to improve safety
            g_val: (B,) constraint violation (scalar per batch)
        """
        B = x0_pred.shape[0]
        H = self.policy.horizon
        action_dim = self.policy.action_dim

        x0 = x0_pred.detach().requires_grad_(True)

        # Denormalize to physical actions
        actions_pred = x0.reshape(B, H, action_dim)
        actions_denorm = self.policy.denormalize_actions(actions_pred)

        # Clamp to valid Dubins action range (no in-place ops — preserves autograd)
        v_clamped = torch.clamp(actions_denorm[..., 0], 0.0, 1.0)
        w_clamped = torch.clamp(actions_denorm[..., 1], -1.0, 1.0)
        actions_clamped = torch.stack([v_clamped, w_clamped], dim=-1)

        # Forward rollout
        trajectory = forward_rollout(robot_state.detach(), actions_clamped, dt=self.dt)

        # Evaluate safety along trajectory
        values, min_val = evaluate_safety_along_trajectory(
            trajectory, obstacle_positions.detach(), self.value_fn,
            time_horizon=self.time_horizon, dt=self.dt,
            obstacle_velocities=obstacle_velocities,
        )
        # values: (B, H+1), min_val: (B,)

        # Exclude t=0 (initial state) — actions can't change it, so its
        # gradient is zero. Including it makes soft-min focus all weight
        # on a waypoint with no gradient, starving later waypoints.
        values_future = values[:, 1:]  # (B, H)

        # Constraint: g = max(0, margin - min_V)
        # Use soft-min for smooth gradients (same as projection.py)
        temperature = SOFTMIN_TEMPERATURE
        weights = torch.softmax(-values_future / temperature, dim=1)  # (B, H)
        soft_min_V = (weights * values_future).sum(dim=1)  # (B,)

        g = torch.relu(self.safety_margin - soft_min_V)  # (B,)

        # ALM objective: lambda * g + (rho/2) * g^2
        lam_detached = lam.detach()
        alm_loss = (lam_detached * g + (self.rho / 2.0) * g ** 2).sum()

        # Gradient w.r.t. x0
        grad = torch.autograd.grad(alm_loss, x0, retain_graph=False)[0]

        # We want to *decrease* the ALM loss, so the correction is -grad.
        # But the alpha parameter already accounts for sign in the caller,
        # so we return -grad (direction of decreasing constraint violation).
        # Normalize for stability.
        grad_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        grad_normalized = grad / grad_norm

        return -grad_normalized, g.detach()

    def sample(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        obstacle_velocities: torch.Tensor = None,
        ddim_steps: int = 20,
        use_layered: bool = True,
    ) -> Tuple[torch.Tensor, dict]:
        """Generate safe actions via ALM-constrained DDIM sampling.

        Args:
            obs: (B, obs_dim)
            robot_state: (B, 3) current [x, y, theta]
            obstacle_positions: (B, N, 2) or (N, 2)
            obstacle_velocities: (B, N, 2) or (N, 2)
            ddim_steps: number of DDIM denoising steps
            use_layered: if True, apply projection fallback after denoising
        Returns:
            actions: (B, H, action_dim)
            info: dict with diagnostics
        """
        B = obs.shape[0]
        device = obs.device
        policy = self.policy

        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)
        if obstacle_velocities is not None and obstacle_velocities.dim() == 2:
            obstacle_velocities = obstacle_velocities.unsqueeze(0).expand(B, -1, -1)

        step_size = policy.T // ddim_steps
        timesteps = list(range(0, policy.T, step_size))[::-1]

        x = torch.randn(B, policy.flat_action_dim, device=device)

        # Initialize dual variable
        lam = torch.zeros(B, device=device)

        # Diagnostics
        lambda_history = []
        g_history = []
        min_V_history = []

        for i, t in enumerate(timesteps):
            with torch.no_grad():
                t_batch = torch.full((B,), t, device=device, dtype=torch.long)
                t_embed = sinusoidal_embedding(t_batch, policy.noise_net.time_embed_dim)
                noise_pred = policy.noise_net(obs, x, t_embed)

                alpha_bar = policy.alphas_cumprod[t]
                x0_pred = (x - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
                x0_pred = torch.clamp(x0_pred, -ACTION_CLAMP, ACTION_CLAMP)

            # Determine if we should apply ALM at this step
            should_constrain = True
            if self.guide_start_step is not None:
                should_constrain = (t <= self.guide_start_step)

            x0_safe = x0_pred
            if should_constrain:
                try:
                    grad, g_val = self._compute_alm_gradient(
                        x0_pred, robot_state, obstacle_positions,
                        lam, obstacle_velocities,
                    )

                    # Apply correction
                    x0_safe = x0_pred + self.alpha * grad
                    x0_safe = torch.clamp(x0_safe, -ACTION_CLAMP, ACTION_CLAMP)

                    # Update dual variable (key insight from Constrained Diffusers:
                    # lambda accumulates, giving constraint memory across steps)
                    lam = torch.relu(lam + self.rho * g_val)

                    # Record diagnostics
                    lambda_history.append(lam.mean().item())
                    g_history.append(g_val.mean().item())

                except RuntimeError as e:
                    import warnings
                    warnings.warn(f"ALM gradient failed at DDIM step {i}: {e}")
                    lambda_history.append(lam.mean().item())
                    g_history.append(0.0)
            else:
                lambda_history.append(lam.mean().item())
                g_history.append(0.0)

            # Evaluate min-V at this step for diagnostics
            with torch.no_grad():
                actions_check = x0_safe.reshape(B, policy.horizon, policy.action_dim)
                actions_denorm = policy.denormalize_actions(actions_check)
                actions_denorm[..., 0] = torch.clamp(actions_denorm[..., 0], 0.0, 1.0)
                actions_denorm[..., 1] = torch.clamp(actions_denorm[..., 1], -1.0, 1.0)
                traj_check = forward_rollout(robot_state.detach(), actions_denorm, dt=self.dt)
                _, min_v = evaluate_safety_along_trajectory(
                    traj_check, obstacle_positions.detach(), self.value_fn,
                    time_horizon=self.time_horizon, dt=self.dt,
                    obstacle_velocities=obstacle_velocities,
                )
                min_V_history.append(min_v.mean().item())

            # DDIM step
            with torch.no_grad():
                if i < len(timesteps) - 1:
                    t_prev = timesteps[i + 1]
                    alpha_bar_prev = policy.alphas_cumprod[t_prev]
                else:
                    alpha_bar_prev = torch.tensor(1.0, device=device)

                dir_xt = torch.sqrt(1 - alpha_bar_prev) * noise_pred
                x = torch.sqrt(alpha_bar_prev) * x0_safe + dir_xt

        # Denormalize final actions
        actions = x.reshape(B, policy.horizon, policy.action_dim)
        actions = policy.denormalize_actions(actions)

        info = {
            "lambda_history": lambda_history,
            "g_history": g_history,
            "min_V_history": min_V_history,
            "final_lambda": lam.mean().item(),
            "used_projection_fallback": False,
        }

        # Post-loop verification + projection fallback (layered safety)
        if use_layered and self.projection is not None:
            with torch.no_grad():
                traj_final = forward_rollout(robot_state.detach(), actions.detach(), dt=self.dt)
                _, min_val_final = evaluate_safety_along_trajectory(
                    traj_final, obstacle_positions.detach(), self.value_fn,
                    time_horizon=self.time_horizon, dt=self.dt,
                    obstacle_velocities=obstacle_velocities,
                )
                info["pre_projection_min_V"] = min_val_final.min().item()

            # If any trajectory is unsafe, apply projection
            if min_val_final.min().item() <= self.safety_margin:
                actions, proj_info = self.projection.project(
                    actions, robot_state, obstacle_positions, obstacle_velocities,
                )
                info["used_projection_fallback"] = True
                info["projection"] = proj_info

        return actions, info
