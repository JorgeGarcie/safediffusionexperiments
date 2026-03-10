"""Differentiable forward dynamics for safety integration.

Implements Dubins car forward rollout in PyTorch (no in-place ops)
for use with autograd-based safety methods.
"""

import torch
from typing import Tuple


def forward_rollout(
    state: torch.Tensor,
    actions: torch.Tensor,
    dt: float = 0.05,
) -> torch.Tensor:
    """Differentiable forward rollout of Dubins car dynamics.

    Given initial state and action sequence, predict future states.
    No in-place operations — fully differentiable.

    Args:
        state: (B, 3) initial state [x, y, theta]
        actions: (B, H, 2) action sequence [(v, omega)_0, ..., (v, omega)_{H-1}]
        dt: integration timestep
    Returns:
        states: (B, H+1, 3) predicted states (including initial)
    """
    B, H, _ = actions.shape
    device = state.device

    trajectory = [state]  # list of (B, 3) tensors
    current = state

    for t in range(H):
        v = actions[:, t, 0]       # (B,)
        omega = actions[:, t, 1]   # (B,)
        x = current[:, 0]
        y = current[:, 1]
        theta = current[:, 2]

        x_new = x + v * torch.cos(theta) * dt
        y_new = y + v * torch.sin(theta) * dt
        theta_new = theta + omega * dt
        # Wrap theta to [-pi, pi] in differentiable way
        theta_new = torch.atan2(torch.sin(theta_new), torch.cos(theta_new))

        current = torch.stack([x_new, y_new, theta_new], dim=-1)
        trajectory.append(current)

    return torch.stack(trajectory, dim=1)  # (B, H+1, 3)


def evaluate_safety_along_trajectory(
    trajectory: torch.Tensor,
    obstacle_positions: torch.Tensor,
    value_fn,
    time_horizon: float = 1.0,
    dt: float = 0.05,
    obstacle_velocities: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate multi-obstacle value function along a trajectory.

    Args:
        trajectory: (B, H+1, 3) predicted states
        obstacle_positions: (B, N, 2) or (N, 2) obstacle positions at t=0
        value_fn: MultiObstacleValue instance
        time_horizon: BRT time horizon
        dt: timestep
        obstacle_velocities: (B, N, 2) or (N, 2) obstacle velocities for
            forward prediction. If None, obstacles are treated as static.
    Returns:
        values: (B, H+1) value at each waypoint
        min_value: (B,) minimum value along trajectory
    """
    B, L, _ = trajectory.shape

    if obstacle_positions.dim() == 2:
        obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)
    if obstacle_velocities is not None and obstacle_velocities.dim() == 2:
        obstacle_velocities = obstacle_velocities.unsqueeze(0).expand(B, -1, -1)

    values = []
    for t_idx in range(L):
        # Time remaining decreases along trajectory
        t_remaining = max(time_horizon - t_idx * dt, 0.0)
        time = torch.full((B, 1), t_remaining, device=trajectory.device)

        # Predict obstacle positions at this future timestep
        if obstacle_velocities is not None:
            obs_pos_t = obstacle_positions + obstacle_velocities * (t_idx * dt)
        else:
            obs_pos_t = obstacle_positions

        V = value_fn.value(trajectory[:, t_idx], obs_pos_t, time)
        values.append(V.squeeze(-1))

    values = torch.stack(values, dim=1)  # (B, L)
    min_value, _ = values.min(dim=1)     # (B,)

    return values, min_value
