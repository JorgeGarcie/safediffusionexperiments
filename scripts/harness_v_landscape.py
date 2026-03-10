"""Harness: Investigate the V landscape in x0 (latent) space vs action space.

Questions:
  Q1. Is V smooth w.r.t. x0 perturbations, or noisy/flat?
  Q2. Does the autograd gradient match finite differences?
  Q3. How does a perturbation in x0 map to a change in physical actions?
  Q4. Compare: V landscape in physical action space (where projection works)
      vs V landscape in x0 space (where ALM fails)
"""

import sys
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.dubins_env import DubinsCarEnv
from models.diffusion_policy import sinusoidal_embedding  # noqa: DiffusionPolicy loaded via evaluate helper
from models.deepreach_value import MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory
from scripts.evaluate import load_diffusion_policy, load_deepreach_value
from config import DUBINS_DT, ACTION_CLAMP, SOFTMIN_TEMPERATURE


def get_x0_pred(policy, obs, seed=42):
    """Get a deterministic x0_pred from DDIM."""
    torch.manual_seed(seed)
    B = obs.shape[0]
    device = obs.device

    step_size = policy.T // 20
    timesteps = list(range(0, policy.T, step_size))[::-1]
    x = torch.randn(B, policy.flat_action_dim, device=device)

    with torch.no_grad():
        for i, t in enumerate(timesteps):
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_embed = sinusoidal_embedding(t_batch, policy.noise_net.time_embed_dim)
            noise_pred = policy.noise_net(obs, x, t_embed)
            alpha_bar = policy.alphas_cumprod[t]
            x0_pred = (x - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
            x0_pred = torch.clamp(x0_pred, -ACTION_CLAMP, ACTION_CLAMP)

            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_bar_prev = policy.alphas_cumprod[t_prev]
            else:
                alpha_bar_prev = torch.tensor(1.0, device=device)
            dir_xt = torch.sqrt(1 - alpha_bar_prev) * noise_pred
            x = torch.sqrt(alpha_bar_prev) * x0_pred + dir_xt

    return x0_pred, x  # last x0_pred and final x (should be similar at t=0)


def eval_V_from_x0(x0, policy, value_fn, robot_state, obs_pos, obs_vel):
    """Evaluate min-V by going x0 -> denormalize -> rollout -> V."""
    B = x0.shape[0]
    actions = x0.reshape(B, policy.horizon, policy.action_dim)
    actions = policy.denormalize_actions(actions)
    v_c = torch.clamp(actions[..., 0], 0.0, 1.0)
    w_c = torch.clamp(actions[..., 1], -1.0, 1.0)
    actions_clamped = torch.stack([v_c, w_c], dim=-1)
    traj = forward_rollout(robot_state, actions_clamped, dt=DUBINS_DT)
    vals, min_v = evaluate_safety_along_trajectory(
        traj, obs_pos, value_fn, time_horizon=1.0, dt=DUBINS_DT,
        obstacle_velocities=obs_vel,
    )
    return min_v.item(), vals


def eval_V_from_actions(actions, value_fn, robot_state, obs_pos, obs_vel):
    """Evaluate min-V directly from physical actions."""
    v_c = torch.clamp(actions[..., 0], 0.0, 1.0)
    w_c = torch.clamp(actions[..., 1], -1.0, 1.0)
    actions_clamped = torch.stack([v_c, w_c], dim=-1)
    traj = forward_rollout(robot_state, actions_clamped, dt=DUBINS_DT)
    vals, min_v = evaluate_safety_along_trajectory(
        traj, obs_pos, value_fn, time_horizon=1.0, dt=DUBINS_DT,
        obstacle_velocities=obs_vel,
    )
    return min_v.item(), vals


def main():
    device = torch.device("cpu")
    ckpt_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
    policy = load_diffusion_policy(os.path.join(ckpt_dir, "diffusion_policy_best.pt"), device)
    value_model = load_deepreach_value(os.path.join(ckpt_dir, "deepreach_value.pt"), device)
    value_fn = MultiObstacleValue(value_model)
    env = DubinsCarEnv()

    output_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(output_dir, exist_ok=True)

    # Find a seed where V is near the unsafe boundary
    print("Finding a challenging seed...")
    challenging_seed = None
    for seed in range(100):
        obs, _ = env.reset(seed=seed)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        robot_state = torch.tensor(env.state, dtype=torch.float32, device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32, device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32, device=device).unsqueeze(0)

        x0_pred, _ = get_x0_pred(policy, obs_t, seed=seed)
        min_v, _ = eval_V_from_x0(x0_pred, policy, value_fn, robot_state, obs_pos, obs_vel)

        if min_v < 0.3:  # near-ish to unsafe
            challenging_seed = seed
            print(f"  seed {seed}: min_V = {min_v:.4f}")
            if min_v < 0.1:
                break

    if challenging_seed is None:
        challenging_seed = 22
        print(f"  No very challenging seed found, using {challenging_seed}")

    # Set up the scenario
    obs, _ = env.reset(seed=challenging_seed)
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    robot_state = torch.tensor(env.state, dtype=torch.float32, device=device).unsqueeze(0)
    obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32, device=device).unsqueeze(0)
    obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32, device=device).unsqueeze(0)

    x0_pred, _ = get_x0_pred(policy, obs_t, seed=challenging_seed)
    base_min_v, _ = eval_V_from_x0(x0_pred, policy, value_fn, robot_state, obs_pos, obs_vel)
    print(f"\nUsing seed {challenging_seed}, base min_V = {base_min_v:.4f}")

    # Get physical actions for comparison
    B = 1
    base_actions = x0_pred.reshape(B, policy.horizon, policy.action_dim)
    base_actions_phys = policy.denormalize_actions(base_actions).detach()

    # === Q1 & Q4: V landscape — sweep along random directions ===
    print("\n--- Q1 & Q4: V landscape in x0 vs physical action space ---")

    num_directions = 10
    num_steps = 41
    eps_range_x0 = np.linspace(-2.0, 2.0, num_steps)
    eps_range_phys = np.linspace(-0.3, 0.3, num_steps)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # x0-space sweep
    all_v_x0 = []
    for d in range(num_directions):
        torch.manual_seed(d * 7 + 1)
        direction = torch.randn_like(x0_pred)
        direction = direction / direction.norm()

        v_vals = []
        for eps in eps_range_x0:
            x0_pert = x0_pred + eps * direction
            x0_pert = torch.clamp(x0_pert, -ACTION_CLAMP, ACTION_CLAMP)
            mv, _ = eval_V_from_x0(x0_pert, policy, value_fn, robot_state, obs_pos, obs_vel)
            v_vals.append(mv)
        all_v_x0.append(v_vals)
        axes[0, 0].plot(eps_range_x0, v_vals, alpha=0.4, linewidth=1)

    axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5, label='V=0 (unsafe)')
    axes[0, 0].axhline(y=base_min_v, color='blue', linestyle=':', alpha=0.5, label=f'base V={base_min_v:.3f}')
    axes[0, 0].set_xlabel('Perturbation magnitude (x0 space)')
    axes[0, 0].set_ylabel('min V along trajectory')
    axes[0, 0].set_title('(a) V landscape in x0 (latent) space')
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    # Physical action-space sweep
    all_v_phys = []
    for d in range(num_directions):
        torch.manual_seed(d * 7 + 1)
        direction = torch.randn_like(base_actions_phys)
        direction = direction / direction.norm()

        v_vals = []
        for eps in eps_range_phys:
            actions_pert = base_actions_phys + eps * direction
            mv, _ = eval_V_from_actions(actions_pert, value_fn, robot_state, obs_pos, obs_vel)
            v_vals.append(mv)
        all_v_phys.append(v_vals)
        axes[0, 1].plot(eps_range_phys, v_vals, alpha=0.4, linewidth=1)

    axes[0, 1].axhline(y=0, color='red', linestyle='--', alpha=0.5, label='V=0 (unsafe)')
    axes[0, 1].axhline(y=base_min_v, color='blue', linestyle=':', alpha=0.5, label=f'base V={base_min_v:.3f}')
    axes[0, 1].set_xlabel('Perturbation magnitude (physical action space)')
    axes[0, 1].set_ylabel('min V along trajectory')
    axes[0, 1].set_title('(b) V landscape in physical action space')
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    # === Q2: Autograd vs finite difference ===
    print("\n--- Q2: Autograd gradient vs finite differences ---")

    x0_grad_input = x0_pred.detach().requires_grad_(True)
    actions_g = x0_grad_input.reshape(B, policy.horizon, policy.action_dim)
    actions_g = policy.denormalize_actions(actions_g)
    v_c = torch.clamp(actions_g[..., 0], 0.0, 1.0)
    w_c = torch.clamp(actions_g[..., 1], -1.0, 1.0)
    actions_clamped = torch.stack([v_c, w_c], dim=-1)
    traj = forward_rollout(robot_state.detach(), actions_clamped, dt=DUBINS_DT)
    vals, min_v_tensor = evaluate_safety_along_trajectory(
        traj, obs_pos.detach(), value_fn, time_horizon=1.0, dt=DUBINS_DT,
        obstacle_velocities=obs_vel,
    )

    # Use soft-min for gradient
    weights = torch.softmax(-vals / SOFTMIN_TEMPERATURE, dim=1)
    soft_min = (weights * vals).sum()
    autograd = torch.autograd.grad(soft_min, x0_grad_input)[0]

    print(f"  Autograd gradient norm: {autograd.norm().item():.6f}")
    print(f"  Autograd gradient max:  {autograd.abs().max().item():.6f}")
    print(f"  Autograd gradient mean: {autograd.abs().mean().item():.6f}")

    # Finite differences
    fd_grad = torch.zeros_like(x0_pred)
    h = 0.01
    for i in range(min(x0_pred.shape[1], 32)):  # check first 32 dims
        x0_plus = x0_pred.clone()
        x0_plus[0, i] += h
        v_plus, _ = eval_V_from_x0(x0_plus, policy, value_fn, robot_state, obs_pos, obs_vel)
        x0_minus = x0_pred.clone()
        x0_minus[0, i] -= h
        v_minus, _ = eval_V_from_x0(x0_minus, policy, value_fn, robot_state, obs_pos, obs_vel)
        fd_grad[0, i] = (v_plus - v_minus) / (2 * h)

    fd_norm = fd_grad[0, :32].norm().item()
    print(f"  Finite diff gradient norm (first 32 dims): {fd_norm:.6f}")
    print(f"  Finite diff gradient max:  {fd_grad[0, :32].abs().max().item():.6f}")

    # Compare directions
    ag_32 = autograd[0, :32]
    fd_32 = fd_grad[0, :32]
    if ag_32.norm() > 1e-10 and fd_32.norm() > 1e-10:
        cosine = torch.dot(ag_32, fd_32) / (ag_32.norm() * fd_32.norm())
        print(f"  Cosine similarity (autograd vs FD): {cosine.item():.4f}")
    else:
        print(f"  Cannot compute cosine — one or both gradients are near-zero")

    # Plot gradient comparison
    axes[1, 0].bar(range(32), autograd[0, :32].detach().numpy(), alpha=0.5, label='Autograd', width=0.4)
    axes[1, 0].bar(np.arange(32) + 0.4, fd_grad[0, :32].numpy(), alpha=0.5, label='Finite diff', width=0.4)
    axes[1, 0].set_xlabel('x0 dimension')
    axes[1, 0].set_ylabel('dV/dx0_i')
    axes[1, 0].set_title('(c) Gradient: autograd vs finite difference (first 32 dims)')
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    # === Q3: How x0 perturbation maps to action change ===
    print("\n--- Q3: x0 perturbation → physical action change ---")

    x0_pert = x0_pred + 0.5 * (autograd / autograd.norm().clamp(min=1e-8))
    actions_base = policy.denormalize_actions(x0_pred.reshape(B, policy.horizon, policy.action_dim))
    actions_pert = policy.denormalize_actions(x0_pert.reshape(B, policy.horizon, policy.action_dim))

    action_delta = (actions_pert - actions_base).detach()
    print(f"  x0 perturbation norm: 0.5")
    print(f"  Physical action delta norm: {action_delta.norm().item():.6f}")
    print(f"  Physical action delta max:  {action_delta.abs().max().item():.6f}")
    print(f"  Action std (normalization): {policy.action_std}")

    # Compute: how much does V change per unit physical action change?
    # Finite diff in physical space
    fd_grad_phys = torch.zeros_like(base_actions_phys)
    for t_idx in range(policy.horizon):
        for a_idx in range(policy.action_dim):
            a_plus = base_actions_phys.clone()
            a_plus[0, t_idx, a_idx] += h
            v_plus, _ = eval_V_from_actions(a_plus, value_fn, robot_state, obs_pos, obs_vel)
            a_minus = base_actions_phys.clone()
            a_minus[0, t_idx, a_idx] -= h
            v_minus, _ = eval_V_from_actions(a_minus, value_fn, robot_state, obs_pos, obs_vel)
            fd_grad_phys[0, t_idx, a_idx] = (v_plus - v_minus) / (2 * h)

    print(f"\n  Physical action gradient (FD):")
    print(f"    norm: {fd_grad_phys.norm().item():.6f}")
    print(f"    max:  {fd_grad_phys.abs().max().item():.6f}")
    print(f"    per-step norms: {[fd_grad_phys[0, t].norm().item() for t in range(policy.horizon)]}")

    # Plot physical gradient by timestep
    v_grad = fd_grad_phys[0, :, 0].numpy()
    w_grad = fd_grad_phys[0, :, 1].numpy()
    axes[1, 1].bar(range(policy.horizon), v_grad, alpha=0.6, label='dV/dv', width=0.4)
    axes[1, 1].bar(np.arange(policy.horizon) + 0.4, w_grad, alpha=0.6, label='dV/dω', width=0.4)
    axes[1, 1].set_xlabel('Timestep in horizon')
    axes[1, 1].set_ylabel('dV/d(action)')
    axes[1, 1].set_title('(d) Physical action gradient by timestep')
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(f'V Landscape Analysis (seed {challenging_seed}, base min_V={base_min_v:.4f})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'v_landscape_analysis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {save_path}")

    env.close()


if __name__ == "__main__":
    main()
