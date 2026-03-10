"""MPPI-style trajectory filtering for safe diffusion policy.

Path A: Sample M trajectories from the unguided diffusion policy,
score each by HJ value function, select the safest (or weighted average).
Optionally apply post-denoise projection on the winner.

Role in paper: strong baseline showing filtering alone helps but
motivates in-loop constrained sampling (Path B).
"""

import torch
from typing import Optional, Tuple

from models.diffusion_policy import DiffusionPolicy
from models.deepreach_value import MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory
from safety.projection import SafetyProjection
from config import DUBINS_DT


class MPPIFilter:
    """MPPI-style importance-weighted trajectory selection.

    1. Batch-sample M trajectories from diffusion policy (single forward pass)
    2. Forward-rollout each through Dubins dynamics
    3. Evaluate V(x,t) along each trajectory
    4. Select best trajectory via softmax weighting on min-V
    5. Optionally project the winner for extra safety
    """

    def __init__(
        self,
        policy: DiffusionPolicy,
        value_fn: MultiObstacleValue,
        num_samples: int = 64,
        temperature: float = 10.0,
        dt: float = DUBINS_DT,
        time_horizon: float = 1.0,
        projection: Optional[SafetyProjection] = None,
        selection: str = "best",  # "best" or "weighted"
    ):
        self.policy = policy
        self.value_fn = value_fn
        self.num_samples = num_samples
        self.temperature = temperature
        self.dt = dt
        self.time_horizon = time_horizon
        self.projection = projection
        self.selection = selection

    @torch.no_grad()
    def sample(
        self,
        obs: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        obstacle_velocities: torch.Tensor = None,
        use_ddim: bool = True,
        ddim_steps: int = 20,
    ) -> Tuple[torch.Tensor, dict]:
        """Generate safe actions via MPPI filtering.

        Args:
            obs: (B, obs_dim) — currently B=1 expected
            robot_state: (B, 3) current [x, y, theta]
            obstacle_positions: (B, N, 2) or (N, 2)
            obstacle_velocities: (B, N, 2) or (N, 2) optional
        Returns:
            actions: (B, H, action_dim) selected safe actions
            info: dict with selection statistics
        """
        B = obs.shape[0]
        M = self.num_samples
        device = obs.device

        # Expand obs to (B*M, obs_dim) for batch sampling
        obs_expanded = obs.repeat_interleave(M, dim=0)  # (B*M, obs_dim)

        # Sample M trajectories in one batch
        if use_ddim:
            actions_all = self.policy.sample_ddim(obs_expanded, num_steps=ddim_steps)
        else:
            actions_all = self.policy.sample_ddpm(obs_expanded)
        # actions_all: (B*M, H, 2)

        H = actions_all.shape[1]

        # Expand robot state and obstacles
        robot_expanded = robot_state.repeat_interleave(M, dim=0)  # (B*M, 3)

        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)
        obs_pos_expanded = obstacle_positions.repeat_interleave(M, dim=0)

        vel_expanded = None
        if obstacle_velocities is not None:
            if obstacle_velocities.dim() == 2:
                obstacle_velocities = obstacle_velocities.unsqueeze(0).expand(B, -1, -1)
            vel_expanded = obstacle_velocities.repeat_interleave(M, dim=0)

        # Forward rollout all trajectories
        trajectories = forward_rollout(robot_expanded, actions_all, dt=self.dt)
        # trajectories: (B*M, H+1, 3)

        # Evaluate safety along each trajectory
        values, min_vals = evaluate_safety_along_trajectory(
            trajectories, obs_pos_expanded, self.value_fn,
            time_horizon=self.time_horizon, dt=self.dt,
            obstacle_velocities=vel_expanded,
        )
        # min_vals: (B*M,)

        # Reshape to (B, M)
        min_vals = min_vals.reshape(B, M)
        actions_all = actions_all.reshape(B, M, H, -1)

        # MPPI-style softmax weighting on min-V (higher V = safer)
        weights = torch.softmax(self.temperature * min_vals, dim=1)  # (B, M)

        info = {
            "min_V_best": min_vals.max(dim=1).values.mean().item(),
            "min_V_worst": min_vals.min(dim=1).values.mean().item(),
            "min_V_mean": min_vals.mean().item(),
        }

        if self.selection == "best":
            # Select trajectory with highest min-V (safest)
            best_idx = min_vals.argmax(dim=1)  # (B,)
            selected = actions_all[torch.arange(B, device=device), best_idx]  # (B, H, 2)
        else:
            # Weighted average of all trajectories
            weights_expanded = weights.unsqueeze(-1).unsqueeze(-1)  # (B, M, 1, 1)
            selected = (weights_expanded * actions_all).sum(dim=1)  # (B, H, 2)

        # Optionally apply projection on the selected trajectory
        if self.projection is not None:
            selected, proj_info = self.projection.project(
                selected, robot_state, obstacle_positions, obstacle_velocities,
            )
            info["projection"] = proj_info

        return selected, info
