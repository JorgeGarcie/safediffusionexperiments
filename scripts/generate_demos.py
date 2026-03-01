"""Generate expert demonstrations for the Dubins Car environment.

Uses RRT* planner with proportional controller fallback.
Saves demos as .npz files with 'observations' and 'actions' keys.
"""

import sys
import os
import argparse
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.dubins_env import DubinsCarEnv
from planning.rrt_star import RRTStar, ProportionalController


def run_rrt_demo(env, planner, seed):
    """Try to generate a demo using RRT* planner."""
    obs, _ = env.reset(seed=seed)
    start = env.state.copy()
    goal = env.goal_position.copy()
    obstacles = env.obstacle_positions.copy()

    result = planner.plan(start, goal, obstacles, seed=seed)
    if result is None:
        return None

    states, controls = result

    # Execute planned controls in the env and record observations/actions
    obs, _ = env.reset(seed=seed)
    observations = [obs.copy()]
    actions = []

    for i in range(len(controls)):
        action = controls[i].astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        observations.append(obs.copy())

        if info.get("collision", False):
            return None  # collision during execution (obstacle moved)
        if info.get("reached_goal", False):
            break
        if terminated or truncated:
            break

    if not info.get("reached_goal", False):
        # Check if we're close enough
        if info.get("dist_to_goal", float("inf")) > env.goal_radius * 2:
            return None

    observations = np.array(observations[:-1], dtype=np.float32)  # align with actions
    actions = np.array(actions, dtype=np.float32)

    if len(actions) < 10:
        return None  # too short

    return observations, actions


def run_proportional_demo(env, controller, seed):
    """Generate a demo using the proportional controller."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    observations = [obs.copy()]
    actions = []

    for step in range(env.max_steps):
        action = controller.get_action(
            env.state, env.goal_position, env.obstacle_positions, rng
        )
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        observations.append(obs.copy())

        if info.get("collision", False):
            return None
        if info.get("reached_goal", False):
            break
        if terminated or truncated:
            break

    if not info.get("reached_goal", False):
        return None

    observations = np.array(observations[:-1], dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)

    if len(actions) < 10:
        return None

    return observations, actions


def main():
    parser = argparse.ArgumentParser(description="Generate expert demonstrations")
    parser.add_argument("--num_demos", type=int, default=500)
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "data", "demos"))
    parser.add_argument("--method", type=str, default="proportional",
                        choices=["rrt", "proportional", "both"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    env = DubinsCarEnv()
    planner = RRTStar()
    controller = ProportionalController()

    demos_saved = 0
    attempts = 0
    max_attempts = args.num_demos * 10

    pbar = tqdm(total=args.num_demos, desc="Generating demos")

    while demos_saved < args.num_demos and attempts < max_attempts:
        seed = args.seed + attempts
        attempts += 1

        result = None

        if args.method in ("rrt", "both"):
            result = run_rrt_demo(env, planner, seed)

        if result is None and args.method in ("proportional", "both"):
            result = run_proportional_demo(env, controller, seed)

        if result is None:
            continue

        observations, actions = result
        path = os.path.join(args.output_dir, f"demo_{demos_saved:04d}.npz")
        np.savez(path, observations=observations, actions=actions)
        demos_saved += 1
        pbar.update(1)

    pbar.close()
    print(f"Generated {demos_saved} demos in {attempts} attempts "
          f"(success rate: {demos_saved / max(attempts, 1) * 100:.1f}%)")
    print(f"Saved to {args.output_dir}")

    env.close()


if __name__ == "__main__":
    main()
