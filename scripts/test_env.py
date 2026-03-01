"""Test script: verify env, random rollouts, and observation space."""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from envs.dubins_env import DubinsCarEnv


def main():
    env = DubinsCarEnv(render_mode=None)
    obs, info = env.reset(seed=42)

    # Verify observation space
    expected_dim = 3 + 2 + env.num_obstacles * 4  # state + goal + obstacles(x,y,vx,vy)
    assert obs.shape == (expected_dim,), f"Expected obs dim {expected_dim}, got {obs.shape}"
    print(f"Observation shape: {obs.shape} (expected {expected_dim})")
    print(f"  State [x,y,theta]: {obs[:3]}")
    print(f"  Goal [gx,gy]:      {obs[3:5]}")
    print(f"  Obstacles:         {obs[5:].reshape(-1, 4)}")
    print(f"Action space: {env.action_space}")
    print(f"Initial state: {env.state}")

    total_reward = 0.0
    for step in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            print(f"Episode ended at step {step + 1}: {info}")
            break

    print(f"Total reward: {total_reward:.2f}")
    print(f"Final state: {env.state}")
    print(f"Final info: {info}")

    # Plot
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    lo, hi = env.world_bounds
    margin = 0.6
    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(lo - margin, hi + margin)
    ax.set_aspect("equal")
    ax.set_title("Dubins Car - Random Policy", fontsize=11)
    ax.grid(True, alpha=0.15, linewidth=0.5)

    rect = patches.Rectangle((lo, lo), hi - lo, hi - lo,
                              linewidth=1.2, edgecolor="black", facecolor="white")
    ax.add_patch(rect)

    ax.add_patch(plt.Circle(env.goal_position, env.goal_radius,
                            fc="#b5e8b5", ec="#2d8a2d", lw=1, label="Goal"))

    for i in range(env.num_obstacles):
        pos = env.obstacle_positions[i]
        ax.add_patch(plt.Circle(pos, env.obstacle_radius, fc="#f4c2c2", ec="#c0392b",
                                lw=1, label="Obstacle" if i == 0 else None))

    traj = np.array(env.trajectory)
    ax.plot(traj[:, 0], traj[:, 1], "-", color="#2c3e50", linewidth=1.2,
            alpha=0.8, label="Trajectory")
    ax.plot(traj[0, 0], traj[0, 1], "o", color="#2d8a2d", markersize=7,
            markeredgecolor="black", markeredgewidth=0.6, zorder=5, label="Start")
    ax.plot(traj[-1, 0], traj[-1, 1], "s", color="#c0392b", markersize=7,
            markeredgecolor="black", markeredgewidth=0.6, zorder=5, label="End")

    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.set_xlabel(r"$x$", fontsize=11)
    ax.set_ylabel(r"$y$", fontsize=11)

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "..", "test_trajectory.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close()

    env.close()
    print("\nAll checks passed!")


if __name__ == "__main__":
    main()
