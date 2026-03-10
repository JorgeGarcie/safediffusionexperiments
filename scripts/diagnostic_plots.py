"""Diagnostic plots for Path B: ALM Constrained Sampling.

Generates:
  1. Lambda evolution across DDIM steps
  2. Constraint violation (g) across DDIM steps
  3. Per-step min-V improvement across DDIM steps
  4. Comparison: guidance vs constrained per-step safety margin
"""

import sys
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.dubins_env import DubinsCarEnv
from models.diffusion_policy import DiffusionPolicy
from models.deepreach_value import DeepReachValue, MultiObstacleValue
from safety.constrained_sampler import ConstrainedSampler
from safety.projection import SafetyProjection
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory
from scripts.evaluate import load_diffusion_policy, load_deepreach_value


def collect_constrained_diagnostics(
    policy, value_fn, env, device, num_episodes=20,
    rho=1.0, alpha=0.5, seeds=None,
):
    """Run constrained sampler and collect per-step diagnostics."""
    projection = SafetyProjection(value_fn, safety_margin=0.05)
    sampler = ConstrainedSampler(
        policy, value_fn, rho=rho, alpha=alpha, projection=projection,
    )

    all_lambda = []
    all_g = []
    all_min_V = []
    all_collisions = []

    if seeds is None:
        seeds = list(range(num_episodes))

    for seed in tqdm(seeds[:num_episodes], desc=f"Constrained (rho={rho}, alpha={alpha})"):
        obs, _ = env.reset(seed=seed)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        robot_state = torch.tensor(env.state, dtype=torch.float32, device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32, device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32, device=device).unsqueeze(0)

        actions, info = sampler.sample(
            obs_t, robot_state, obs_pos, obs_vel, use_layered=True,
        )

        all_lambda.append(info["lambda_history"])
        all_g.append(info["g_history"])
        all_min_V.append(info["min_V_history"])

        # Run episode to check collision
        obs, _ = env.reset(seed=seed)
        action_chunk = actions[0].detach().cpu().numpy()
        collided = False
        for t in range(min(len(action_chunk), env.max_steps)):
            action = np.clip(action_chunk[t], env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, ep_info = env.step(action)
            if ep_info.get("collision", False):
                collided = True
                break
            if terminated or truncated:
                break
        all_collisions.append(collided)

    return {
        "lambda": np.array(all_lambda),    # (num_episodes, num_ddim_steps)
        "g": np.array(all_g),
        "min_V": np.array(all_min_V),
        "collisions": np.array(all_collisions),
    }


def plot_lambda_evolution(diag, save_path, rho, alpha):
    """Plot 1: Lambda (dual variable) across DDIM steps."""
    fig, ax = plt.subplots(figsize=(8, 4))
    lam = diag["lambda"]  # (N, steps)
    steps = np.arange(lam.shape[1])

    # Individual traces (light)
    for i in range(min(len(lam), 20)):
        ax.plot(steps, lam[i], color="steelblue", alpha=0.15, linewidth=0.8)

    # Mean + std
    mean = lam.mean(axis=0)
    std = lam.std(axis=0)
    ax.plot(steps, mean, color="steelblue", linewidth=2, label="Mean λ")
    ax.fill_between(steps, mean - std, mean + std, color="steelblue", alpha=0.2)

    ax.set_xlabel("DDIM Step (reverse)")
    ax.set_ylabel("λ (dual variable)")
    ax.set_title(f"Dual Variable Evolution (ρ={rho}, α={alpha})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_constraint_violation(diag, save_path, rho, alpha):
    """Plot 2: Constraint violation g across DDIM steps."""
    fig, ax = plt.subplots(figsize=(8, 4))
    g = diag["g"]
    steps = np.arange(g.shape[1])

    for i in range(min(len(g), 20)):
        ax.plot(steps, g[i], color="tomato", alpha=0.15, linewidth=0.8)

    mean = g.mean(axis=0)
    std = g.std(axis=0)
    ax.plot(steps, mean, color="tomato", linewidth=2, label="Mean g")
    ax.fill_between(steps, mean - std, mean + std, color="tomato", alpha=0.2)

    ax.axhline(y=0, color="green", linestyle="--", alpha=0.5, label="g=0 (feasible)")
    ax.set_xlabel("DDIM Step (reverse)")
    ax.set_ylabel("g = max(0, margin - V)")
    ax.set_title(f"Constraint Violation (ρ={rho}, α={alpha})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_min_V_evolution(diag, save_path, rho, alpha):
    """Plot 3: Min-V along predicted trajectory at each DDIM step."""
    fig, ax = plt.subplots(figsize=(8, 4))
    min_V = diag["min_V"]
    steps = np.arange(min_V.shape[1])

    for i in range(min(len(min_V), 20)):
        ax.plot(steps, min_V[i], color="seagreen", alpha=0.15, linewidth=0.8)

    mean = min_V.mean(axis=0)
    std = min_V.std(axis=0)
    ax.plot(steps, mean, color="seagreen", linewidth=2, label="Mean min-V")
    ax.fill_between(steps, mean - std, mean + std, color="seagreen", alpha=0.2)

    ax.axhline(y=0, color="red", linestyle="--", alpha=0.5, label="V=0 (unsafe boundary)")
    ax.set_xlabel("DDIM Step (reverse)")
    ax.set_ylabel("min V along trajectory")
    ax.set_title(f"Safety Margin Evolution (ρ={rho}, α={alpha})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_combined_dashboard(diag, save_path, rho, alpha):
    """Combined 2x2 diagnostic dashboard."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    lam = diag["lambda"]
    g = diag["g"]
    min_V = diag["min_V"]
    steps = np.arange(lam.shape[1])

    # (0,0) Lambda evolution
    ax = axes[0, 0]
    for i in range(min(len(lam), 20)):
        ax.plot(steps, lam[i], color="steelblue", alpha=0.15, linewidth=0.8)
    mean = lam.mean(axis=0)
    std = lam.std(axis=0)
    ax.plot(steps, mean, color="steelblue", linewidth=2, label="Mean λ")
    ax.fill_between(steps, mean - std, mean + std, color="steelblue", alpha=0.2)
    ax.set_ylabel("λ (dual variable)")
    ax.set_title("(a) Dual Variable λ")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (0,1) Constraint violation
    ax = axes[0, 1]
    for i in range(min(len(g), 20)):
        ax.plot(steps, g[i], color="tomato", alpha=0.15, linewidth=0.8)
    mean = g.mean(axis=0)
    std = g.std(axis=0)
    ax.plot(steps, mean, color="tomato", linewidth=2, label="Mean g")
    ax.fill_between(steps, mean - std, mean + std, color="tomato", alpha=0.2)
    ax.axhline(y=0, color="green", linestyle="--", alpha=0.5)
    ax.set_ylabel("g = max(0, margin - V)")
    ax.set_title("(b) Constraint Violation")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (1,0) Min-V evolution
    ax = axes[1, 0]
    for i in range(min(len(min_V), 20)):
        ax.plot(steps, min_V[i], color="seagreen", alpha=0.15, linewidth=0.8)
    mean = min_V.mean(axis=0)
    std = min_V.std(axis=0)
    ax.plot(steps, mean, color="seagreen", linewidth=2, label="Mean min-V")
    ax.fill_between(steps, mean - std, mean + std, color="seagreen", alpha=0.2)
    ax.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("DDIM Step")
    ax.set_ylabel("min V along trajectory")
    ax.set_title("(c) Safety Margin")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (1,1) Summary stats
    ax = axes[1, 1]
    ax.axis("off")
    collision_rate = diag["collisions"].mean()
    final_min_V = min_V[:, -1]
    final_lam = lam[:, -1]
    final_g = g[:, -1]

    text = (
        f"Hyperparameters:\n"
        f"  ρ = {rho},  α = {alpha}\n"
        f"  DDIM steps = {lam.shape[1]}\n"
        f"  Episodes = {len(lam)}\n\n"
        f"Results:\n"
        f"  Collision rate: {collision_rate:.1%}\n"
        f"  Final min-V (mean): {final_min_V.mean():.4f}\n"
        f"  Final min-V (worst): {final_min_V.min():.4f}\n"
        f"  Final λ (mean): {final_lam.mean():.4f}\n"
        f"  Final g (mean): {final_g.mean():.4f}\n"
        f"  Episodes with g>0 at end: {(final_g > 0).sum()}/{len(final_g)}\n"
    )
    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=11,
            verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax.set_title("(d) Summary")

    fig.suptitle(f"ALM Constrained Sampling Diagnostics (ρ={rho}, α={alpha})",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Diagnostic plots for constrained sampler")
    parser.add_argument("--num_episodes", type=int, default=20)
    parser.add_argument("--rho", type=float, nargs="+", default=[1.0])
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.5])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load models
    ckpt_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
    policy = load_diffusion_policy(
        os.path.join(ckpt_dir, "diffusion_policy_best.pt"), device)
    value_model = load_deepreach_value(
        os.path.join(ckpt_dir, "deepreach_value.pt"), device)
    multi_value = MultiObstacleValue(value_model)

    env = DubinsCarEnv()
    seeds = list(range(args.num_episodes))

    # Run for each hyperparameter combo
    for rho in args.rho:
        for alpha in args.alpha:
            print(f"\n--- rho={rho}, alpha={alpha} ---")
            diag = collect_constrained_diagnostics(
                policy, multi_value, env, device,
                num_episodes=args.num_episodes,
                rho=rho, alpha=alpha, seeds=seeds,
            )

            tag = f"rho{rho}_alpha{alpha}"
            plot_combined_dashboard(
                diag,
                os.path.join(args.output_dir, f"diagnostics_{tag}.png"),
                rho, alpha,
            )
            plot_lambda_evolution(
                diag,
                os.path.join(args.output_dir, f"lambda_evolution_{tag}.png"),
                rho, alpha,
            )
            plot_min_V_evolution(
                diag,
                os.path.join(args.output_dir, f"min_V_evolution_{tag}.png"),
                rho, alpha,
            )

    env.close()


if __name__ == "__main__":
    main()
