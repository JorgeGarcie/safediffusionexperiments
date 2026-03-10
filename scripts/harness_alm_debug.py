"""Harness: Debug ALM constrained sampler.

Answer these specific questions:
  Q1. Is the ALM gradient direction correct? (Does stepping along it increase V?)
  Q2. When ALM activates (g > 0), does x0_safe have higher V than x0_pred?
  Q3. Does the denoiser overwrite the correction at the next step?
  Q4. Why does ALM-only (28%) perform WORSE than baseline (20%)?
  Q5. At re-planning steps where collisions happen, does ALM see the danger?

Methodology: instrument a single DDIM sampling pass, log everything.
"""

import sys
import os
import numpy as np  # noqa: used in array operations below
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.dubins_env import DubinsCarEnv
from models.diffusion_policy import sinusoidal_embedding  # noqa: DiffusionPolicy loaded via evaluate helper
from models.deepreach_value import MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory
from safety.projection import SafetyProjection  # noqa: used conditionally in layered mode
from scripts.evaluate import load_diffusion_policy, load_deepreach_value
from config import (
    DUBINS_DT, ACTION_CLAMP, SOFTMIN_TEMPERATURE,
    SAFETY_MARGIN, ALM_RHO, ALM_ALPHA,
)


def instrumented_constrained_sample(
    policy, value_fn, obs, robot_state, obstacle_positions,
    obstacle_velocities=None, rho=ALM_RHO, alpha=ALM_ALPHA,
    ddim_steps=20, guide_start_step=25,
):
    """Single DDIM pass with full instrumentation.

    Returns detailed per-step log for debugging.
    """
    B = obs.shape[0]
    device = obs.device
    dt = DUBINS_DT

    if obstacle_positions.dim() == 2:
        obstacle_positions = obstacle_positions.unsqueeze(0).expand(B, -1, -1)
    if obstacle_velocities is not None and obstacle_velocities.dim() == 2:
        obstacle_velocities = obstacle_velocities.unsqueeze(0).expand(B, -1, -1)

    step_size = policy.T // ddim_steps
    timesteps = list(range(0, policy.T, step_size))[::-1]

    x = torch.randn(B, policy.flat_action_dim, device=device)
    lam = torch.zeros(B, device=device)

    step_log = []

    for i, t in enumerate(timesteps):
        entry = {"ddim_step": i, "t": t}

        with torch.no_grad():
            t_batch = torch.full((B,), t, device=device, dtype=torch.long)
            t_embed = sinusoidal_embedding(t_batch, policy.noise_net.time_embed_dim)
            noise_pred = policy.noise_net(obs, x, t_embed)
            alpha_bar = policy.alphas_cumprod[t]
            x0_pred = (x - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
            x0_pred = torch.clamp(x0_pred, -ACTION_CLAMP, ACTION_CLAMP)

        # Evaluate x0_pred safety BEFORE any correction
        with torch.no_grad():
            actions_pred = x0_pred.reshape(B, policy.horizon, policy.action_dim)
            actions_denorm = policy.denormalize_actions(actions_pred)
            actions_denorm_clamped = actions_denorm.clone()
            actions_denorm_clamped[..., 0] = torch.clamp(actions_denorm_clamped[..., 0], 0.0, 1.0)
            actions_denorm_clamped[..., 1] = torch.clamp(actions_denorm_clamped[..., 1], -1.0, 1.0)
            traj_pred = forward_rollout(robot_state.detach(), actions_denorm_clamped, dt=dt)
            vals_pred, minV_pred = evaluate_safety_along_trajectory(
                traj_pred, obstacle_positions.detach(), value_fn,
                time_horizon=1.0, dt=dt, obstacle_velocities=obstacle_velocities,
            )
            entry["x0_pred_min_V"] = minV_pred.item()
            entry["x0_pred_future_min_V"] = vals_pred[0, 1:].min().item()

        should_constrain = (t <= guide_start_step) if guide_start_step is not None else True
        entry["should_constrain"] = should_constrain

        x0_safe = x0_pred
        entry["g_val"] = 0.0
        entry["lambda"] = lam.item()
        entry["grad_norm_raw"] = 0.0
        entry["correction_magnitude"] = 0.0

        if should_constrain:
            # Compute ALM gradient WITH instrumentation
            x0 = x0_pred.detach().requires_grad_(True)
            actions_for_grad = x0.reshape(B, policy.horizon, policy.action_dim)
            actions_for_grad = policy.denormalize_actions(actions_for_grad)
            v_clamped = torch.clamp(actions_for_grad[..., 0], 0.0, 1.0)
            w_clamped = torch.clamp(actions_for_grad[..., 1], -1.0, 1.0)
            actions_for_grad_c = torch.stack([v_clamped, w_clamped], dim=-1)

            traj_grad = forward_rollout(robot_state.detach(), actions_for_grad_c, dt=dt)
            vals_grad, _ = evaluate_safety_along_trajectory(
                traj_grad, obstacle_positions.detach(), value_fn,
                time_horizon=1.0, dt=dt, obstacle_velocities=obstacle_velocities,
            )

            # Exclude t=0 — initial state can't be changed by actions
            vals_future = vals_grad[:, 1:]
            weights = torch.softmax(-vals_future / SOFTMIN_TEMPERATURE, dim=1)
            soft_min_V = (weights * vals_future).sum(dim=1)
            g = torch.relu(SAFETY_MARGIN - soft_min_V)

            entry["g_val"] = g.item()
            entry["soft_min_V_pred"] = soft_min_V.item()

            if g.item() > 0:
                # ALM loss and gradient
                alm_loss = (lam.detach() * g + (rho / 2.0) * g ** 2).sum()
                grad = torch.autograd.grad(alm_loss, x0)[0]
                raw_norm = grad.norm().item()
                grad_normalized = -grad / grad.norm(dim=-1, keepdim=True).clamp(min=1e-8)

                entry["grad_norm_raw"] = raw_norm

                # Apply correction
                x0_safe = x0_pred + alpha * grad_normalized
                x0_safe = torch.clamp(x0_safe, -ACTION_CLAMP, ACTION_CLAMP)
                entry["correction_magnitude"] = (x0_safe - x0_pred).norm().item()

                # Q1: Did the correction ACTUALLY improve V?
                with torch.no_grad():
                    actions_safe = x0_safe.reshape(B, policy.horizon, policy.action_dim)
                    actions_safe_d = policy.denormalize_actions(actions_safe)
                    actions_safe_d[..., 0] = torch.clamp(actions_safe_d[..., 0], 0.0, 1.0)
                    actions_safe_d[..., 1] = torch.clamp(actions_safe_d[..., 1], -1.0, 1.0)
                    traj_safe = forward_rollout(robot_state.detach(), actions_safe_d, dt=dt)
                    vals_safe, minV_safe = evaluate_safety_along_trajectory(
                        traj_safe, obstacle_positions.detach(), value_fn,
                        time_horizon=1.0, dt=dt, obstacle_velocities=obstacle_velocities,
                    )
                    entry["x0_safe_min_V"] = minV_safe.item()
                    future_min_safe = vals_safe[0, 1:].min().item()
                    future_min_pred = entry["x0_pred_future_min_V"]
                    entry["future_V_delta"] = future_min_safe - future_min_pred
                    entry["future_V_improved"] = future_min_safe > future_min_pred
                    entry["V_improved"] = minV_safe.item() > minV_pred.item()
                    entry["V_delta"] = minV_safe.item() - minV_pred.item()

                # Update dual
                lam = torch.relu(lam + rho * g.detach())
                entry["lambda_after"] = lam.item()
            else:
                entry["x0_safe_min_V"] = entry["x0_pred_min_V"]
                entry["V_improved"] = False
                entry["V_delta"] = 0.0
                entry["lambda_after"] = lam.item()
        else:
            entry["x0_safe_min_V"] = entry["x0_pred_min_V"]
            entry["V_improved"] = False
            entry["V_delta"] = 0.0
            entry["lambda_after"] = lam.item()

        # DDIM step
        with torch.no_grad():
            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                alpha_bar_prev = policy.alphas_cumprod[t_prev]
            else:
                alpha_bar_prev = torch.tensor(1.0, device=device)
            dir_xt = torch.sqrt(1 - alpha_bar_prev) * noise_pred
            x = torch.sqrt(alpha_bar_prev) * x0_safe + dir_xt

        step_log.append(entry)

    # Final actions
    actions = x.reshape(B, policy.horizon, policy.action_dim)
    actions = policy.denormalize_actions(actions)
    return actions, step_log


def run_baseline_sample(policy, obs, ddim_steps=20):
    """Run baseline DDIM for fair comparison."""
    with torch.no_grad():
        return policy.sample_ddim(obs, num_steps=ddim_steps)


def main():
    device = torch.device("cpu")
    ckpt_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
    policy = load_diffusion_policy(os.path.join(ckpt_dir, "diffusion_policy_best.pt"), device)
    value_model = load_deepreach_value(os.path.join(ckpt_dir, "deepreach_value.pt"), device)
    value_fn = MultiObstacleValue(value_model)

    env = DubinsCarEnv()

    # --- Q4: Why is ALM worse than baseline? ---
    # Run same seeds with both methods, compare per-seed
    print("=" * 70)
    print("Q4: ALM vs Baseline per-seed comparison")
    print("=" * 70)

    num_seeds = 30
    baseline_unsafe = 0
    alm_unsafe = 0
    alm_activated_count = 0

    for seed in range(num_seeds):
        obs, _ = env.reset(seed=seed)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        robot_state = torch.tensor(env.state, dtype=torch.float32, device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32, device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32, device=device).unsqueeze(0)

        # Set same random seed for fair comparison
        torch.manual_seed(seed * 1000)
        baseline_actions = run_baseline_sample(policy, obs_t)

        torch.manual_seed(seed * 1000)
        alm_actions, step_log = instrumented_constrained_sample(
            policy, value_fn, obs_t, robot_state, obs_pos, obs_vel,
        )

        # Check if ALM activated at any step
        alm_activated = any(e["g_val"] > 0 for e in step_log)
        if alm_activated:
            alm_activated_count += 1

        # Evaluate both
        with torch.no_grad():
            traj_b = forward_rollout(robot_state, baseline_actions, dt=DUBINS_DT)
            _, minV_b = evaluate_safety_along_trajectory(
                traj_b, obs_pos, value_fn, time_horizon=1.0, dt=DUBINS_DT,
                obstacle_velocities=obs_vel,
            )
            traj_a = forward_rollout(robot_state, alm_actions, dt=DUBINS_DT)
            _, minV_a = evaluate_safety_along_trajectory(
                traj_a, obs_pos, value_fn, time_horizon=1.0, dt=DUBINS_DT,
                obstacle_velocities=obs_vel,
            )

        b_unsafe = minV_b.item() < 0
        a_unsafe = minV_a.item() < 0
        if b_unsafe:
            baseline_unsafe += 1
        if a_unsafe:
            alm_unsafe += 1

        marker = ""
        if alm_activated:
            marker += " [ALM ACTIVE]"
        if a_unsafe and not b_unsafe:
            marker += " *** ALM MADE WORSE ***"
        if b_unsafe and not a_unsafe:
            marker += " +++ ALM HELPED +++"

        if alm_activated or b_unsafe or a_unsafe:
            print(f"  seed {seed:3d}: baseline minV={minV_b.item():+.4f}  "
                  f"ALM minV={minV_a.item():+.4f}{marker}")

    print(f"\nSummary: baseline unsafe {baseline_unsafe}/{num_seeds}, "
          f"ALM unsafe {alm_unsafe}/{num_seeds}, "
          f"ALM activated {alm_activated_count}/{num_seeds}")

    # --- Q1-Q3: Detailed step analysis on a hard case ---
    # Find a seed where baseline is unsafe
    print("\n" + "=" * 70)
    print("Q1-Q3: Detailed step analysis on hard cases")
    print("=" * 70)

    for seed in range(50):
        obs, _ = env.reset(seed=seed)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        robot_state = torch.tensor(env.state, dtype=torch.float32, device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32, device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32, device=device).unsqueeze(0)

        torch.manual_seed(seed * 1000)
        alm_actions, step_log = instrumented_constrained_sample(
            policy, value_fn, obs_t, robot_state, obs_pos, obs_vel,
        )

        activated_steps = [e for e in step_log if e["g_val"] > 0]
        if not activated_steps:
            continue

        print(f"\n--- Seed {seed} (ALM activated at {len(activated_steps)} steps) ---")
        print(f"  Robot: {env.state}, Obstacles: {env.obstacle_positions}")

        for e in step_log:
            if e["g_val"] > 0 or e["ddim_step"] in [0, len(step_log) - 1]:
                constrain_str = "Y" if e["should_constrain"] else "N"
                future_delta = e.get("future_V_delta", 0.0)
                future_imp = e.get("future_V_improved", False)
                print(f"  step {e['ddim_step']:2d} (t={e['t']:3d}) | "
                      f"g={e['g_val']:.4f} | "
                      f"lam={e['lambda']:.3f} | "
                      f"V_all={e['x0_pred_min_V']:+.4f} | "
                      f"V_future={e.get('x0_pred_future_min_V', 0):+.4f} | "
                      f"fut_delta={future_delta:+.4f} ({'+' if future_imp else '-'}) | "
                      f"grad={e['grad_norm_raw']:.5f}")

        # Q3: Check if correction persists to next step
        for j in range(len(step_log) - 1):
            if step_log[j]["g_val"] > 0 and step_log[j]["V_improved"]:
                next_pred = step_log[j + 1]["x0_pred_min_V"]
                this_safe = step_log[j]["x0_safe_min_V"]
                persisted = next_pred >= this_safe - SAFETY_MARGIN  # tolerance
                print(f"  >> Q3 step {j}->{j+1}: corrected to V={this_safe:.4f}, "
                      f"next x0_pred V={next_pred:.4f} "
                      f"{'PERSISTED' if persisted else 'OVERWRITTEN'}")

        if len([s for s in range(50) if s != seed]) > 3:
            # Show at most 4 detailed cases
            break

    env.close()


if __name__ == "__main__":
    main()
