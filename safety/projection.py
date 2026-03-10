"""Safety projection for diffusion policy.

After full denoising, forward-rollout the clean actions, evaluate safety,
and if any waypoint is unsafe, backprop through dynamics to push actions
toward safety via gradient ascent on V.

Method B from the plan: post-hoc projection onto safe set.
"""

import torch
from typing import Tuple

from models.deepreach_value import MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory, soft_min_safety
from config import SAFETY_MARGIN, DUBINS_DT


class SafetyProjection:
    """Post-hoc safety projection of diffusion policy actions.

    After full denoising:
    1. Forward-rollout clean actions to get predicted states
    2. Evaluate V at each waypoint
    3. If any V <= delta (safety margin): backprop through dynamics,
       step actions along gradient of V
    4. Re-clip actions to valid range
    5. Repeat (max_iterations)
    """

    def __init__(
        self,
        value_fn: MultiObstacleValue,
        safety_margin: float = SAFETY_MARGIN,
        step_size: float = 0.1,
        max_iterations: int = 10,
        dt: float = DUBINS_DT,
        time_horizon: float = 1.0,
        v_range: Tuple[float, float] = (0.0, 1.0),
        omega_range: Tuple[float, float] = (-1.0, 1.0),
    ):
        self.value_fn = value_fn
        self.safety_margin = safety_margin
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.dt = dt
        self.time_horizon = time_horizon
        self.v_range = v_range
        self.omega_range = omega_range

    def _clip_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Clip actions to valid range."""
        v = actions[..., 0].clamp(self.v_range[0], self.v_range[1])
        omega = actions[..., 1].clamp(self.omega_range[0], self.omega_range[1])
        return torch.stack([v, omega], dim=-1)

    @torch.enable_grad()
    def project(
        self,
        actions: torch.Tensor,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        obstacle_velocities: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, dict]:
        """Project actions toward safety.

        Args:
            actions: (B, H, 2) action chunks from diffusion policy
            robot_state: (B, 3) current robot state [x, y, theta]
            obstacle_positions: (B, N, 2) or (N, 2) obstacle positions
            obstacle_velocities: (B, N, 2) or (N, 2) obstacle velocities (optional)
        Returns:
            safe_actions: (B, H, 2) projected actions
            info: dict with projection statistics
        """
        B, H, _ = actions.shape
        device = actions.device

        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)

        actions_proj = actions.detach().clone()
        robot_state_det = robot_state.detach()
        obs_det = obstacle_positions.detach()
        vel_det = obstacle_velocities.detach() if obstacle_velocities is not None else None

        info = {
            "num_iterations": 0,
            "initial_min_V": None,
            "final_min_V": None,
            "initially_unsafe": False,
        }

        for iteration in range(self.max_iterations):
            # Make actions differentiable
            actions_opt = actions_proj.detach().requires_grad_(True)

            # Forward rollout
            trajectory = forward_rollout(robot_state_det, actions_opt, dt=self.dt)

            # Evaluate safety (with predicted obstacle motion)
            values, min_val = evaluate_safety_along_trajectory(
                trajectory, obs_det, self.value_fn,
                time_horizon=self.time_horizon, dt=self.dt,
                obstacle_velocities=vel_det,
            )

            if iteration == 0:
                info["initial_min_V"] = min_val.min().item()
                info["initially_unsafe"] = (min_val.min().item() <= self.safety_margin)

            # Check if all trajectories are safe
            if min_val.min().item() > self.safety_margin:
                info["num_iterations"] = iteration
                info["final_min_V"] = min_val.min().item()
                return self._clip_actions(actions_proj), info

            # Compute gradient over future waypoints only — t=0 is the
            # initial state, which actions cannot change.
            # (Stopping criterion above still checks all waypoints.)
            weighted_value = soft_min_safety(values[:, 1:]).sum()

            grad = torch.autograd.grad(weighted_value, actions_opt)[0]

            # Gradient ascent on V (increase safety)
            grad_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            normalized_grad = grad / grad_norm
            actions_proj = actions_proj + self.step_size * normalized_grad

            # Clip to valid range
            actions_proj = self._clip_actions(actions_proj)

        # Final evaluation
        with torch.no_grad():
            trajectory = forward_rollout(robot_state_det, actions_proj, dt=self.dt)
            values, min_val = evaluate_safety_along_trajectory(
                trajectory, obs_det, self.value_fn,
                time_horizon=self.time_horizon, dt=self.dt,
                obstacle_velocities=vel_det,
            )
            info["final_min_V"] = min_val.min().item()

        info["num_iterations"] = self.max_iterations
        return self._clip_actions(actions_proj), info
