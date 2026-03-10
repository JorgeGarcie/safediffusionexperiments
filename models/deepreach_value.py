"""DeepReach value function for Hamilton-Jacobi reachability.

Trains a SIREN network to solve the HJI PDE for a Dubins car avoiding
circular obstacles. The value function V(x, t) satisfies:
  V(x, t) <= 0  =>  state x is unsafe within time horizon t

Multi-obstacle composition: V_total(x, t) = min_i V_i(x_rel_i, t)

The gradient nabla_x V is used by the safety filter to steer away from
unsafe regions.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple

from models.siren import SIREN
from config import ACTION_CLAMP, COLLISION_RADIUS


class DubinsRelativeDynamics:
    """Dubins car dynamics relative to a single circular obstacle.

    Relative state: [x_rel, y_rel, theta] where
        (x_rel, y_rel) = pos_robot - pos_obstacle
    Controls: [v, omega] (linear and angular velocity)

    dx_rel/dt = v * cos(theta)  (obstacle assumed quasi-static)
    dy_rel/dt = v * sin(theta)
    dtheta/dt = omega
    """

    def __init__(self, v_range=(0.0, 1.0), omega_range=(-1.0, 1.0)):
        self.v_min, self.v_max = v_range
        self.omega_min, self.omega_max = omega_range

    def optimal_control(self, state: torch.Tensor, dvdx: torch.Tensor):
        """Compute optimal control for the avoid BRT (minimizing V over controls).

        For avoid mode, the evader (robot) minimizes V (tries to escape),
        so we pick controls that minimize the Hamiltonian.

        dvdx: (batch, 3) gradients [dV/dx_rel, dV/dy_rel, dV/dtheta]
        """
        # dV/dx * v*cos(theta) + dV/dy * v*sin(theta) + dV/dtheta * omega
        # Minimize over v and omega

        theta = state[:, 2]  # (batch,)
        coeff_v = dvdx[:, 0] * torch.cos(theta) + dvdx[:, 1] * torch.sin(theta)
        coeff_omega = dvdx[:, 2]

        # Optimal v: pick v_min or v_max depending on sign of coeff_v
        v_opt = torch.where(coeff_v <= 0, self.v_max, self.v_min)
        # Optimal omega: pick omega that minimizes
        omega_opt = torch.where(coeff_omega <= 0,
                                torch.tensor(self.omega_max, device=state.device),
                                torch.tensor(self.omega_min, device=state.device))

        return v_opt, omega_opt

    def hamiltonian(self, state: torch.Tensor, dvdx: torch.Tensor) -> torch.Tensor:
        """Compute Hamiltonian H = min_u (dvdx^T f(x, u)).

        For avoid BRT, H = min over robot controls.
        """
        v_opt, omega_opt = self.optimal_control(state, dvdx)
        theta = state[:, 2]

        H = (dvdx[:, 0] * v_opt * torch.cos(theta) +
             dvdx[:, 1] * v_opt * torch.sin(theta) +
             dvdx[:, 2] * omega_opt)
        return H


class DeepReachValue(nn.Module):
    """Value function V(x, t) trained via DeepReach (self-supervised HJI PDE loss).

    For a single obstacle, the target (unsafe) set is:
        l(x) = collision_radius - ||[x_rel, y_rel]||
    (negative outside obstacle, positive inside)

    Multi-obstacle: V_total = min_i V_i(x_rel_i, t)
    """

    def __init__(
        self,
        state_dim: int = 3,
        hidden_dim: int = 512,
        num_layers: int = 3,
        omega_0: float = 30.0,
        collision_radius: float = COLLISION_RADIUS,  # robot_r + obstacle_r
        time_horizon: float = 1.0,
        v_range: Tuple[float, float] = (0.0, 1.0),
        omega_range: Tuple[float, float] = (-1.0, 1.0),
    ):
        super().__init__()
        self.state_dim = state_dim
        self.collision_radius = collision_radius
        self.time_horizon = time_horizon

        # SIREN: input = [x_rel, y_rel, theta, t] = 4 dims
        self.net = SIREN(
            in_dim=state_dim + 1,
            out_dim=1,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            omega_0=omega_0,
        )

        self.dynamics = DubinsRelativeDynamics(v_range=v_range, omega_range=omega_range)

        # Normalization bounds for input coordinates
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))

    def _normalize_input(self, state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Normalize and concatenate state + time for network input."""
        # Normalize state
        s_norm = (state - self.state_mean) / (self.state_std + 1e-8)
        # Normalize time to [-1, 1]
        t_norm = 2.0 * time / self.time_horizon - 1.0
        return torch.cat([s_norm, t_norm], dim=-1)

    def forward(self, state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Compute V(state, time) for a single obstacle.

        Args:
            state: (B, 3) relative state [x_rel, y_rel, theta]
            time: (B, 1) time within BRT horizon
        Returns:
            value: (B, 1)
        """
        x = self._normalize_input(state, time)
        return self.net(x)

    def target_function(self, state: torch.Tensor) -> torch.Tensor:
        """Compute l(x) = collision_radius - ||pos_rel||.

        Positive inside unsafe set, negative outside.
        """
        pos = state[:, :2]
        dist = torch.norm(pos, dim=-1, keepdim=True)
        return self.collision_radius - dist

    def hji_loss(self, state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Self-supervised HJI-VI PDE loss.

        The value function must satisfy:
            min(V(x,t) - l(x), dV/dt + H(x, dV/dx)) = 0  for t > 0
            V(x, 0) = l(x)

        We use the 'minWith=target' formulation.
        """
        state = state.requires_grad_(True)
        time = time.requires_grad_(True)

        V = self.forward(state, time)

        # Compute gradients
        grad_outputs = torch.ones_like(V)
        grads = torch.autograd.grad(V, [state, time], grad_outputs=grad_outputs,
                                    create_graph=True)
        dvdx = grads[0]  # (B, 3)
        dvdt = grads[1]  # (B, 1)

        # Hamiltonian
        H = self.dynamics.hamiltonian(state, dvdx)  # (B,)

        # HJI-VI: dV/dt + H = 0, subject to V >= l(x)
        lx = self.target_function(state)  # (B, 1)

        # minWith='target': loss = || min(V - l(x), dV/dt + H) ||^2
        hji_residual = dvdt.squeeze(-1) + H  # (B,)
        vi_residual = V.squeeze(-1) - lx.squeeze(-1)  # (B,)

        loss = torch.mean(torch.min(vi_residual, hji_residual) ** 2)

        # Terminal condition: V(x, 0) = l(x)
        # (handled by sampling t=0 in the training data)

        return loss

    def value(self, state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Compute value function (alias for forward)."""
        return self.forward(state, time)

    def gradient(self, state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Compute gradient nabla_x V(state, time) via autograd.

        Args:
            state: (B, 3) — must have requires_grad=True or will be set
            time: (B, 1)
        Returns:
            grad_x: (B, 3)
        """
        state = state.detach().requires_grad_(True)
        V = self.forward(state, time)
        grad_x = torch.autograd.grad(
            V.sum(), state, create_graph=False, retain_graph=False
        )[0]
        return grad_x

    def is_safe(self, state: torch.Tensor, time: torch.Tensor,
                threshold: float = 0.0) -> torch.Tensor:
        """Check if states are safe (V > threshold).

        Args:
            state: (B, 3)
            time: (B, 1)
            threshold: safety margin
        Returns:
            safe: (B,) boolean tensor
        """
        V = self.forward(state, time).squeeze(-1)
        return V > threshold


class MultiObstacleValue(nn.Module):
    """Composes single-obstacle value functions via min for conservative safety.

    V_total(x, t) = min_i V_i(x_rel_i, t)
    """

    def __init__(self, single_obstacle_model: DeepReachValue):
        super().__init__()
        self.model = single_obstacle_model

    def _compute_relative_states(
        self,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute relative states for each obstacle.

        Args:
            robot_state: (B, 3) [x, y, theta]
            obstacle_positions: (B, N, 2) or (N, 2) obstacle [x, y]
        Returns:
            rel_states: (B, N, 3) [x_rel, y_rel, theta] per obstacle
        """
        if obstacle_positions.dim() == 2:
            obstacle_positions = obstacle_positions.unsqueeze(0).expand(
                robot_state.shape[0], -1, -1)

        B, N, _ = obstacle_positions.shape
        robot_pos = robot_state[:, :2].unsqueeze(1).expand(-1, N, -1)  # (B, N, 2)
        theta = robot_state[:, 2:3].unsqueeze(1).expand(-1, N, -1)    # (B, N, 1)

        rel_pos = robot_pos - obstacle_positions  # (B, N, 2)
        rel_states = torch.cat([rel_pos, theta], dim=-1)  # (B, N, 3)
        return rel_states

    def value(
        self,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Compute min_i V_i(x_rel_i, t).

        Args:
            robot_state: (B, 3)
            obstacle_positions: (B, N, 2) or (N, 2)
            time: (B, 1)
        Returns:
            V_total: (B, 1)
        """
        rel_states = self._compute_relative_states(robot_state, obstacle_positions)
        B, N, _ = rel_states.shape

        # Flatten for batch processing
        rel_flat = rel_states.reshape(B * N, 3)
        t_flat = time.repeat_interleave(N, dim=0)  # (B*N, 1)

        V_flat = self.model.value(rel_flat, t_flat)  # (B*N, 1)
        V_per_obs = V_flat.reshape(B, N)  # (B, N)

        # Conservative: the most dangerous obstacle has the largest V (most positive
        # in the trained BRT convention where V > 0 = unsafe). Take max, then negate
        # so the rest of the codebase can use V > 0 = safe convention.
        V_total, _ = V_per_obs.max(dim=1, keepdim=True)  # (B, 1)
        return -V_total

    def gradient(
        self,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gradient of V_total w.r.t. robot_state.

        Uses the gradient from the obstacle giving the minimum V.

        Args:
            robot_state: (B, 3)
            obstacle_positions: (B, N, 2) or (N, 2)
            time: (B, 1)
        Returns:
            grad: (B, 3)
        """
        robot_state = robot_state.detach().requires_grad_(True)
        V = self.value(robot_state, obstacle_positions, time)
        grad = torch.autograd.grad(V.sum(), robot_state)[0]
        return grad

    def is_safe(
        self,
        robot_state: torch.Tensor,
        obstacle_positions: torch.Tensor,
        time: torch.Tensor,
        threshold: float = 0.0,
    ) -> torch.Tensor:
        """Check safety across all obstacles."""
        V = self.value(robot_state, obstacle_positions, time)
        return (V.squeeze(-1) > threshold)


def train_deepreach(
    model: DeepReachValue,
    num_epochs: int = 5000,
    batch_size: int = 4096,
    lr: float = 2e-5,
    state_range: Tuple = ((-ACTION_CLAMP, ACTION_CLAMP), (-ACTION_CLAMP, ACTION_CLAMP), (-np.pi, np.pi)),
    time_horizon: float = 1.0,
    device: str = "cuda",
    log_interval: int = 100,
):
    """Train DeepReach value function via self-supervised HJI loss.

    Samples random (state, time) pairs and minimizes HJI-VI PDE residual.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_epochs)

    # Set normalization stats
    means = torch.tensor([(r[0] + r[1]) / 2 for r in state_range], device=device)
    stds = torch.tensor([(r[1] - r[0]) / 2 for r in state_range], device=device)
    model.state_mean.copy_(means)
    model.state_std.copy_(stds)

    for epoch in range(num_epochs):
        # Sample random states
        states = torch.zeros(batch_size, 3, device=device)
        for i, (lo, hi) in enumerate(state_range):
            states[:, i] = torch.rand(batch_size, device=device) * (hi - lo) + lo

        # Sample time: mix of t=0 (for terminal condition) and t>0
        time = torch.rand(batch_size, 1, device=device) * time_horizon
        # Force 10% of samples to t=0
        mask = torch.rand(batch_size, device=device) < 0.1
        time[mask] = 0.0

        # Terminal condition loss
        t0_mask = (time.squeeze(-1) < 1e-6)
        if t0_mask.any():
            V_t0 = model.forward(states[t0_mask], time[t0_mask])
            l_t0 = model.target_function(states[t0_mask])
            terminal_loss = torch.mean((V_t0 - l_t0) ** 2)
        else:
            terminal_loss = torch.tensor(0.0, device=device)

        # HJI loss for t > 0
        interior_mask = ~t0_mask
        if interior_mask.any():
            hji_loss = model.hji_loss(states[interior_mask], time[interior_mask])
        else:
            hji_loss = torch.tensor(0.0, device=device)

        loss = hji_loss + 10.0 * terminal_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % log_interval == 0:
            print(f"Epoch {epoch+1}/{num_epochs} | Loss: {loss.item():.6f} "
                  f"(HJI: {hji_loss.item():.6f}, Terminal: {terminal_loss.item():.6f})")

    return model
