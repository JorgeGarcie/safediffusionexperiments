"""Evaluation script: compare all methods across standardized metrics.

Methods:
  1. Baseline diffusion policy (no safety)
  2. Diffusion + Classifier guidance
  3. Diffusion + Safety projection
  4. RRT* oracle

Metrics (averaged over episodes):
  - Goal success rate
  - Collision rate
  - Safety violation rate (fraction of steps with V < 0)
  - Min V value (closest approach to unsafe boundary)
  - Path length
  - Path smoothness (sum of omega^2)
  - Compute time (wall-clock per action chunk)

Deployment: Receding horizon — generate H=16 steps, execute first 4, re-plan.
"""

import sys
import os
import argparse
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.dubins_env import DubinsCarEnv
from models.diffusion_policy import DiffusionPolicy
from models.deepreach_value import DeepReachValue, MultiObstacleValue
from safety.classifier_guidance import ClassifierGuidance
from safety.projection import SafetyProjection
from safety.mppi_filter import MPPIFilter
from safety.constrained_sampler import ConstrainedSampler
from planning.rrt_star import RRTStar, ProportionalController
from config import COLLISION_RADIUS, SAFETY_MARGIN


def load_diffusion_policy(checkpoint_path, device):
    """Load trained diffusion policy from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)  # noqa: checkpoint contains numpy arrays (action_mean/std)
    args = ckpt.get("args", {})

    model = DiffusionPolicy(
        obs_dim=args.get("obs_dim", 17),
        action_dim=args.get("action_dim", 2),
        horizon=args.get("horizon", 16),
        num_diffusion_steps=args.get("num_diffusion_steps", 100),
        hidden_dim=args.get("hidden_dim", 256),
        num_blocks=args.get("num_blocks", 4),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.set_action_stats(
        torch.tensor(ckpt["action_mean"], device=device),
        torch.tensor(ckpt["action_std"], device=device),
    )
    model.eval()
    return model


def load_deepreach_value(checkpoint_path, device, collision_radius=COLLISION_RADIUS):
    """Load trained DeepReach value function."""
    model = DeepReachValue(
        state_dim=3, hidden_dim=512, num_layers=3,
        collision_radius=collision_radius,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device,
                                     weights_only=True))
    model.eval()
    return model


def evaluate_episode(
    env,
    get_action_fn,
    value_fn=None,
    horizon=16,
    execute_steps=4,
    device="cpu",
):
    """Run a single episode with receding horizon control.

    Args:
        env: DubinsCarEnv
        get_action_fn: callable(obs, env) -> (H, 2) action chunk
        value_fn: MultiObstacleValue for safety metrics (optional)
        horizon: action chunk length
        execute_steps: steps to execute before re-planning
        device: torch device
    Returns:
        metrics: dict of episode metrics
    """
    obs, _ = env.reset()
    total_reward = 0.0
    path_length = 0.0
    smoothness = 0.0
    min_V = float("inf")
    safety_violations = 0
    total_steps = 0
    compute_times = []
    all_states = [env.state.copy()]

    action_buffer = []

    for step in range(env.max_steps):
        # Re-plan if buffer is empty
        if len(action_buffer) == 0:
            t0 = time.time()
            action_chunk = get_action_fn(obs, env)  # (H, 2)
            compute_times.append(time.time() - t0)
            action_buffer = list(action_chunk[:execute_steps])

        action = action_buffer.pop(0)
        action = np.clip(action, env.action_space.low, env.action_space.high)

        prev_state = env.state.copy()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        total_steps += 1

        # Path metrics
        path_length += np.linalg.norm(env.state[:2] - prev_state[:2])
        smoothness += action[1] ** 2  # omega^2
        all_states.append(env.state.copy())

        # Safety metrics
        if value_fn is not None:
            with torch.no_grad():
                robot_state = torch.tensor(env.state, dtype=torch.float32,
                                           device=device).unsqueeze(0)
                obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32,
                                       device=device).unsqueeze(0)
                t_val = torch.ones(1, 1, device=device)
                V = value_fn.value(robot_state, obs_pos, t_val).item()
                if V < min_V:
                    min_V = V
                if V < 0:
                    safety_violations += 1

        if terminated or truncated:
            break

    metrics = {
        "goal_reached": info.get("reached_goal", False),
        "collision": info.get("collision", False),
        "out_of_bounds": info.get("out_of_bounds", False),
        "total_reward": total_reward,
        "path_length": path_length,
        "smoothness": smoothness,
        "min_V": min_V if min_V < float("inf") else 0.0,
        "safety_violation_rate": safety_violations / max(total_steps, 1),
        "num_steps": total_steps,
        "avg_compute_time": np.mean(compute_times) if compute_times else 0.0,
        "trajectory": np.array(all_states),
    }
    return metrics


def make_baseline_action_fn(policy, device, use_ddim=False):
    """Create action function for baseline diffusion policy."""
    def fn(obs, env):
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            if use_ddim:
                actions = policy.sample_ddim(obs_t, num_steps=20)
            else:
                actions = policy.sample_ddpm(obs_t)
            return actions[0].cpu().numpy()
    return fn


def make_guided_action_fn(guidance, device):
    """Create action function for classifier-guided diffusion."""
    def fn(obs, env):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        robot_state = torch.tensor(env.state, dtype=torch.float32,
                                   device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32,
                               device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32,
                               device=device).unsqueeze(0)
        actions = guidance.sample(obs_t, robot_state, obs_pos, obs_vel)
        return actions[0].detach().cpu().numpy()
    return fn


def make_projection_action_fn(policy, projection, device, use_ddim=False):
    """Create action function for projection-filtered diffusion."""
    def fn(obs, env):
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            if use_ddim:
                actions = policy.sample_ddim(obs_t, num_steps=20)
            else:
                actions = policy.sample_ddpm(obs_t)

        robot_state = torch.tensor(env.state, dtype=torch.float32,
                                   device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32,
                               device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32,
                               device=device).unsqueeze(0)
        safe_actions, proj_info = projection.project(actions, robot_state, obs_pos, obs_vel)
        return safe_actions[0].detach().cpu().numpy()
    return fn


def make_rrt_action_fn(planner):
    """Create action function for RRT* oracle."""
    def fn(obs, env):
        start = env.state.copy()
        goal = env.goal_position.copy()
        obstacles = env.obstacle_positions.copy()

        result = planner.plan(start, goal, obstacles, seed=int(time.time() * 1000) % 10000)
        if result is not None:
            states, controls = result
            return controls[:16] if len(controls) >= 16 else np.pad(
                controls, ((0, 16 - len(controls)), (0, 0)), mode="edge"
            )

        # Fallback: proportional controller
        controller = ProportionalController()
        rng = np.random.default_rng()
        actions = []
        for _ in range(16):
            action = controller.get_action(env.state, goal, obstacles, rng)
            actions.append(action)
        return np.array(actions)
    return fn


def make_mppi_action_fn(mppi_filter, device):
    """Create action function for MPPI-filtered diffusion."""
    def fn(obs, env):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        robot_state = torch.tensor(env.state, dtype=torch.float32,
                                   device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32,
                               device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32,
                               device=device).unsqueeze(0)
        actions, info = mppi_filter.sample(obs_t, robot_state, obs_pos, obs_vel)
        return actions[0].detach().cpu().numpy()
    return fn


def make_constrained_action_fn(constrained_sampler, device, use_layered=False):
    """Create action function for ALM-constrained diffusion sampling."""
    def fn(obs, env):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        robot_state = torch.tensor(env.state, dtype=torch.float32,
                                   device=device).unsqueeze(0)
        obs_pos = torch.tensor(env.obstacle_positions, dtype=torch.float32,
                               device=device).unsqueeze(0)
        obs_vel = torch.tensor(env.obstacle_velocities, dtype=torch.float32,
                               device=device).unsqueeze(0)
        actions, info = constrained_sampler.sample(
            obs_t, robot_state, obs_pos, obs_vel, use_layered=use_layered,
        )
        return actions[0].detach().cpu().numpy()
    return fn


def aggregate_metrics(all_metrics):
    """Aggregate metrics across episodes."""
    summary = {}
    n = len(all_metrics)
    summary["goal_success_rate"] = np.mean([m["goal_reached"] for m in all_metrics])
    summary["collision_rate"] = np.mean([m["collision"] for m in all_metrics])
    summary["avg_path_length"] = np.mean([m["path_length"] for m in all_metrics])
    summary["avg_smoothness"] = np.mean([m["smoothness"] for m in all_metrics])
    summary["avg_min_V"] = np.mean([m["min_V"] for m in all_metrics])
    summary["avg_safety_violation_rate"] = np.mean(
        [m["safety_violation_rate"] for m in all_metrics])
    summary["avg_compute_time"] = np.mean([m["avg_compute_time"] for m in all_metrics])
    summary["avg_num_steps"] = np.mean([m["num_steps"] for m in all_metrics])
    return summary


def print_comparison(results):
    """Print comparison table."""
    metrics_to_show = [
        ("goal_success_rate", "Goal Success", "{:.1%}"),
        ("collision_rate", "Collision Rate", "{:.1%}"),
        ("avg_safety_violation_rate", "Safety Viol. Rate", "{:.1%}"),
        ("avg_min_V", "Min V (mean)", "{:.4f}"),
        ("avg_path_length", "Path Length", "{:.2f}"),
        ("avg_smoothness", "Smoothness (sum w^2)", "{:.2f}"),
        ("avg_compute_time", "Compute Time (s)", "{:.4f}"),
    ]

    methods = list(results.keys())
    header = f"{'Metric':<22}" + "".join(f"{m:<18}" for m in methods)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for key, label, fmt in metrics_to_show:
        row = f"{label:<22}"
        for method in methods:
            val = results[method].get(key, 0)
            row += f"{fmt.format(val):<18}"
        print(row)
    print("=" * len(header))


def plot_trajectories(results_episodes, env, save_path):
    """Plot example trajectories for each method."""
    methods = list(results_episodes.keys())
    n = len(methods)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    lo, hi = env.world_bounds

    for ax, method in zip(axes, methods):
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.set_ylim(lo - 0.5, hi + 0.5)
        ax.set_aspect("equal")
        ax.set_title(method)

        # Plot a few trajectories
        for i, ep in enumerate(results_episodes[method][:5]):
            traj = ep["trajectory"]
            color = "green" if ep["goal_reached"] else ("red" if ep["collision"] else "gray")
            ax.plot(traj[:, 0], traj[:, 1], "-", color=color, alpha=0.5, linewidth=1)

        # Goal
        ax.add_patch(plt.Circle(env.goal_position, env.goal_radius,
                                fc="green", alpha=0.2))
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Trajectory plot saved to {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate all methods")
    parser.add_argument("--diffusion_ckpt", type=str, default=None)
    parser.add_argument("--deepreach_ckpt", type=str, default=None)
    parser.add_argument("--num_episodes", type=int, default=200)
    parser.add_argument("--num_seeds", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--execute_steps", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--safety_margin", type=float, default=SAFETY_MARGIN)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "results"))
    parser.add_argument("--methods", type=str, nargs="+",
                        default=["baseline", "guidance", "projection", "rrt"],
                        choices=["baseline", "guidance", "projection", "rrt",
                                 "mppi", "constrained", "constrained_layered"])
    parser.add_argument("--mppi_samples", type=int, default=64)
    parser.add_argument("--mppi_temperature", type=float, default=10.0)
    parser.add_argument("--alm_rho", type=float, default=1.0)
    parser.add_argument("--alm_alpha", type=float, default=0.5)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    env = DubinsCarEnv()

    # Load models
    policy = None
    if args.diffusion_ckpt and os.path.exists(args.diffusion_ckpt):
        policy = load_diffusion_policy(args.diffusion_ckpt, device)
        print("Loaded diffusion policy")
    else:
        ckpt_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
        default_ckpt = os.path.join(ckpt_dir, "diffusion_policy_best.pt")
        if os.path.exists(default_ckpt):
            policy = load_diffusion_policy(default_ckpt, device)
            print(f"Loaded diffusion policy from {default_ckpt}")

    value_model = None
    multi_value = None
    if args.deepreach_ckpt and os.path.exists(args.deepreach_ckpt):
        value_model = load_deepreach_value(args.deepreach_ckpt, device)
        multi_value = MultiObstacleValue(value_model)
        print("Loaded DeepReach value function")
    else:
        ckpt_dir = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
        default_ckpt = os.path.join(ckpt_dir, "deepreach_value.pt")
        if os.path.exists(default_ckpt):
            value_model = load_deepreach_value(default_ckpt, device)
            multi_value = MultiObstacleValue(value_model)
            print(f"Loaded DeepReach value function from {default_ckpt}")

    # Set up methods
    method_fns = {}

    if "baseline" in args.methods and policy is not None:
        method_fns["Baseline"] = make_baseline_action_fn(policy, device)

    if "guidance" in args.methods and policy is not None and multi_value is not None:
        guidance = ClassifierGuidance(
            policy, multi_value,
            guidance_scale=args.guidance_scale,
        )
        method_fns["Guidance"] = make_guided_action_fn(guidance, device)

    if "projection" in args.methods and policy is not None and multi_value is not None:
        projection = SafetyProjection(
            multi_value,
            safety_margin=args.safety_margin,
        )
        method_fns["Projection"] = make_projection_action_fn(
            policy, projection, device)

    if "rrt" in args.methods:
        planner = RRTStar()
        method_fns["RRT*"] = make_rrt_action_fn(planner)

    if "mppi" in args.methods and policy is not None and multi_value is not None:
        projection_for_mppi = SafetyProjection(
            multi_value, safety_margin=args.safety_margin,
        )
        mppi = MPPIFilter(
            policy, multi_value,
            num_samples=args.mppi_samples,
            temperature=args.mppi_temperature,
            projection=projection_for_mppi,
        )
        method_fns["MPPI"] = make_mppi_action_fn(mppi, device)

    if "constrained" in args.methods and policy is not None and multi_value is not None:
        constrained = ConstrainedSampler(
            policy, multi_value,
            rho=args.alm_rho,
            alpha=args.alm_alpha,
        )
        method_fns["Constrained"] = make_constrained_action_fn(
            constrained, device, use_layered=False)

    if "constrained_layered" in args.methods and policy is not None and multi_value is not None:
        projection_for_layered = SafetyProjection(
            multi_value, safety_margin=args.safety_margin,
        )
        constrained_layered = ConstrainedSampler(
            policy, multi_value,
            rho=args.alm_rho,
            alpha=args.alm_alpha,
            projection=projection_for_layered,
        )
        method_fns["Constrained+Layered"] = make_constrained_action_fn(
            constrained_layered, device, use_layered=True)

    if not method_fns:
        print("No methods available. Train models first.")
        return

    # Run evaluation
    results = {}
    results_episodes = {}
    seeds = list(range(args.num_seeds))

    for method_name, action_fn in method_fns.items():
        print(f"\nEvaluating: {method_name}")
        episodes = []

        for seed in tqdm(seeds[:args.num_episodes], desc=method_name):
            env.reset(seed=seed)
            ep_metrics = evaluate_episode(
                env, action_fn, value_fn=multi_value,
                horizon=args.horizon, execute_steps=args.execute_steps,
                device=device,
            )
            episodes.append(ep_metrics)

        results[method_name] = aggregate_metrics(episodes)
        results_episodes[method_name] = episodes

    # Print comparison
    print_comparison(results)

    # Save results
    save_data = {}
    for method, summary in results.items():
        save_data[method] = summary
    np.savez(os.path.join(args.output_dir, "evaluation_results.npz"),
             **{f"{m}_{k}": v for m, s in results.items() for k, v in s.items()})

    # Plot trajectories
    plot_trajectories(results_episodes, env, os.path.join(args.output_dir, "trajectories.png"))

    env.close()


if __name__ == "__main__":
    main()
