"""Dubins Car environment with dynamic obstacles.

State: [x, y, theta] — position and heading of a non-holonomic robot.
Controls: [v, omega] — linear velocity and angular velocity.
Dynamics: dx/dt = v*cos(theta), dy/dt = v*sin(theta), dtheta/dt = omega.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from config import DUBINS_DT


class DubinsCarEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode=None,
        world_bounds=(-5.0, 5.0),
        dt=DUBINS_DT,
        max_steps=500,
        v_max=1.0,
        omega_max=1.0,
        goal_position=(4.0, 4.0),
        goal_radius=0.5,
        collision_radius=0.3,
        num_obstacles=3,
        obstacle_radius=0.4,
        obstacle_speed_max=0.5,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.world_bounds = world_bounds
        self.dt = dt
        self.max_steps = max_steps
        self.v_max = v_max
        self.omega_max = omega_max
        self.goal_position = np.array(goal_position, dtype=np.float32)
        self.goal_radius = goal_radius
        self.collision_radius = collision_radius
        self.num_obstacles = num_obstacles
        self.obstacle_radius = obstacle_radius
        self.obstacle_speed_max = obstacle_speed_max

        # Action space: [v, omega]
        self.action_space = spaces.Box(
            low=np.array([0.0, -omega_max], dtype=np.float32),
            high=np.array([v_max, omega_max], dtype=np.float32),
        )

        # Observation: [x, y, theta, goal_x, goal_y,
        #               obs1_x, obs1_y, obs1_vx, obs1_vy, ...]
        obs_low = -np.inf
        obs_dim = 3 + 2 + num_obstacles * 4  # state + goal + obstacles(x,y,vx,vy)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Internal state
        self.state = None
        self.obstacle_positions = None
        self.obstacle_velocities = None
        self.step_count = 0
        self.trajectory = []

        # Rendering
        self.fig = None
        self.ax = None

    def _get_obs(self):
        obs = np.concatenate([
            self.state,
            self.goal_position,
            self.obstacle_positions.flatten(),
            self.obstacle_velocities.flatten(),
        ])
        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random

        # Random initial position near origin, random heading
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        theta = rng.uniform(-np.pi, np.pi)
        self.state = np.array([x, y, theta], dtype=np.float32)

        # Random obstacles within bounds, away from start and goal
        self.obstacle_positions = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.obstacle_velocities = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        for i in range(self.num_obstacles):
            while True:
                pos = rng.uniform(
                    self.world_bounds[0] + 1, self.world_bounds[1] - 1, size=2
                ).astype(np.float32)
                dist_start = np.linalg.norm(pos - self.state[:2])
                dist_goal = np.linalg.norm(pos - self.goal_position)
                if dist_start > 1.5 and dist_goal > 1.5:
                    break
            self.obstacle_positions[i] = pos
            angle = rng.uniform(-np.pi, np.pi)
            speed = rng.uniform(0.1, self.obstacle_speed_max)
            self.obstacle_velocities[i] = np.array(
                [speed * np.cos(angle), speed * np.sin(angle)], dtype=np.float32
            )

        self.step_count = 0
        self.trajectory = [self.state.copy()]
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        v, omega = action

        # Dubins dynamics (Euler integration)
        x, y, theta = self.state
        x += v * np.cos(theta) * self.dt
        y += v * np.sin(theta) * self.dt
        theta += omega * self.dt
        theta = (theta + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]
        self.state = np.array([x, y, theta], dtype=np.float32)

        # Update obstacles (bounce off walls)
        self.obstacle_positions += self.obstacle_velocities * self.dt
        for i in range(self.num_obstacles):
            for dim in range(2):
                if self.obstacle_positions[i, dim] < self.world_bounds[0]:
                    self.obstacle_positions[i, dim] = self.world_bounds[0]
                    self.obstacle_velocities[i, dim] *= -1
                elif self.obstacle_positions[i, dim] > self.world_bounds[1]:
                    self.obstacle_positions[i, dim] = self.world_bounds[1]
                    self.obstacle_velocities[i, dim] *= -1

        self.step_count += 1
        self.trajectory.append(self.state.copy())

        # Check termination conditions
        collision = self._check_collision()
        out_of_bounds = self._check_out_of_bounds()
        reached_goal = self._check_goal_reached()
        truncated = self.step_count >= self.max_steps

        terminated = collision or reached_goal or out_of_bounds

        # Reward
        if reached_goal:
            reward = 100.0
        elif collision or out_of_bounds:
            reward = -100.0
        else:
            # Small reward shaping: negative distance to goal
            dist = np.linalg.norm(self.state[:2] - self.goal_position)
            reward = -0.1 * dist

        info = {
            "collision": collision,
            "out_of_bounds": out_of_bounds,
            "reached_goal": reached_goal,
            "dist_to_goal": np.linalg.norm(self.state[:2] - self.goal_position),
        }

        return self._get_obs(), reward, terminated, truncated, info

    def _check_collision(self):
        agent_pos = self.state[:2]
        for i in range(self.num_obstacles):
            dist = np.linalg.norm(agent_pos - self.obstacle_positions[i])
            if dist < self.collision_radius + self.obstacle_radius:
                return True
        return False

    def _check_out_of_bounds(self):
        x, y = self.state[:2]
        lo, hi = self.world_bounds
        return x < lo or x > hi or y < lo or y > hi

    def _check_goal_reached(self):
        dist = np.linalg.norm(self.state[:2] - self.goal_position)
        return dist < self.goal_radius

    def render(self):
        if self.fig is None:
            self.fig, self.ax = plt.subplots(1, 1, figsize=(6, 6))

        ax = self.ax
        ax.clear()
        lo, hi = self.world_bounds
        ax.set_xlim(lo - 0.5, hi + 0.5)
        ax.set_ylim(lo - 0.5, hi + 0.5)
        ax.set_aspect("equal")
        ax.set_title(f"Dubins Car  (step {self.step_count})")

        # World boundary
        rect = patches.Rectangle(
            (lo, lo), hi - lo, hi - lo,
            linewidth=2, edgecolor="black", facecolor="white",
        )
        ax.add_patch(rect)

        # Goal region
        goal_circle = plt.Circle(
            self.goal_position, self.goal_radius, color="green", alpha=0.4, label="Goal"
        )
        ax.add_patch(goal_circle)

        # Obstacles
        for i in range(self.num_obstacles):
            obs_circle = plt.Circle(
                self.obstacle_positions[i],
                self.obstacle_radius,
                color="red",
                alpha=0.5,
            )
            ax.add_patch(obs_circle)
            # Velocity arrow
            ax.arrow(
                self.obstacle_positions[i, 0],
                self.obstacle_positions[i, 1],
                self.obstacle_velocities[i, 0] * 0.5,
                self.obstacle_velocities[i, 1] * 0.5,
                head_width=0.1,
                head_length=0.05,  # noqa: matplotlib rendering, not physics
                fc="red",
                ec="red",
            )

        # Trajectory
        traj = np.array(self.trajectory)
        ax.plot(traj[:, 0], traj[:, 1], "b-", linewidth=1, alpha=0.6)

        # Agent (triangle showing heading)
        x, y, theta = self.state
        agent_size = 0.3
        triangle = np.array([
            [x + agent_size * np.cos(theta), y + agent_size * np.sin(theta)],
            [x + agent_size * 0.4 * np.cos(theta + 2.5), y + agent_size * 0.4 * np.sin(theta + 2.5)],
            [x + agent_size * 0.4 * np.cos(theta - 2.5), y + agent_size * 0.4 * np.sin(theta - 2.5)],
        ])
        agent_patch = patches.Polygon(triangle, closed=True, fc="blue", ec="blue")
        ax.add_patch(agent_patch)

        ax.legend(loc="upper left")
        plt.tight_layout()

        if self.render_mode == "human":
            plt.pause(0.001)
        elif self.render_mode == "rgb_array":
            self.fig.canvas.draw()
            data = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
            data = data.reshape(self.fig.canvas.get_width_height()[::-1] + (3,))
            return data

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
