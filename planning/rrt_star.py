"""RRT* planner with Dubins motion primitives for the DubinsCarEnv.

Plans against a static snapshot of obstacle positions (quasi-static assumption).
Uses forward-simulation of [v, omega] controls for the steer function.
"""

import numpy as np
from typing import List, Tuple, Optional

from config import DUBINS_DT


class Node:
    __slots__ = ["state", "parent", "cost", "controls"]

    def __init__(self, state: np.ndarray, parent: Optional["Node"] = None,
                 cost: float = 0.0, controls: Optional[np.ndarray] = None):
        self.state = state          # [x, y, theta]
        self.parent = parent
        self.cost = cost
        self.controls = controls    # controls that got us here from parent


class RRTStar:
    def __init__(
        self,
        world_bounds: Tuple[float, float] = (-5.0, 5.0),
        dt: float = DUBINS_DT,
        v_max: float = 1.0,
        omega_max: float = 1.0,
        collision_radius: float = 0.3,
        obstacle_radius: float = 0.4,
        goal_radius: float = 0.5,
        steer_duration: float = 0.5,
        max_iterations: int = 5000,
        goal_bias: float = 0.2,
        rewire_radius: float = 2.0,
        num_steer_candidates: int = 7,
    ):
        self.world_bounds = world_bounds
        self.dt = dt
        self.v_max = v_max
        self.omega_max = omega_max
        self.collision_radius = collision_radius
        self.obstacle_radius = obstacle_radius
        self.goal_radius = goal_radius
        self.steer_duration = steer_duration
        self.steer_steps = int(steer_duration / dt)
        self.max_iterations = max_iterations
        self.goal_bias = goal_bias
        self.rewire_radius = rewire_radius
        self.num_steer_candidates = num_steer_candidates

    def _forward_simulate(self, state: np.ndarray, v: float, omega: float,
                          steps: int) -> Tuple[np.ndarray, np.ndarray]:
        """Forward simulate Dubins dynamics, return (trajectory, final_state)."""
        traj = np.zeros((steps + 1, 3))
        traj[0] = state.copy()
        x, y, theta = state
        for i in range(steps):
            x += v * np.cos(theta) * self.dt
            y += v * np.sin(theta) * self.dt
            theta += omega * self.dt
            theta = (theta + np.pi) % (2 * np.pi) - np.pi
            traj[i + 1] = [x, y, theta]
        return traj, traj[-1]

    def _collision_free(self, traj: np.ndarray, obstacles: np.ndarray) -> bool:
        """Check if trajectory is collision-free against circular obstacles."""
        lo, hi = self.world_bounds
        combined_r = self.collision_radius + self.obstacle_radius
        for pt in traj:
            # Bounds check
            if pt[0] < lo or pt[0] > hi or pt[1] < lo or pt[1] > hi:
                return False
            # Obstacle check
            for obs_pos in obstacles:
                if np.linalg.norm(pt[:2] - obs_pos) < combined_r:
                    return False
        return True

    def _distance(self, s1: np.ndarray, s2: np.ndarray) -> float:
        """Weighted distance in SE(2): Euclidean + angle difference."""
        pos_dist = np.linalg.norm(s1[:2] - s2[:2])
        angle_diff = abs((s1[2] - s2[2] + np.pi) % (2 * np.pi) - np.pi)
        return pos_dist + 0.3 * angle_diff

    def _sample_random(self, goal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample random state, with goal bias."""
        if rng.random() < self.goal_bias:
            theta = np.arctan2(goal[1], goal[0])  # rough heading toward goal
            return np.array([goal[0], goal[1], theta + rng.uniform(-0.5, 0.5)])
        lo, hi = self.world_bounds
        x = rng.uniform(lo, hi)
        y = rng.uniform(lo, hi)
        theta = rng.uniform(-np.pi, np.pi)
        return np.array([x, y, theta])

    def _nearest(self, nodes: List[Node], target: np.ndarray) -> Node:
        """Find nearest node by SE(2) distance."""
        best = None
        best_dist = float("inf")
        for n in nodes:
            d = self._distance(n.state, target)
            if d < best_dist:
                best_dist = d
                best = n
        return best

    def _near(self, nodes: List[Node], target: np.ndarray) -> List[Node]:
        """Find nodes within rewire radius."""
        return [n for n in nodes
                if self._distance(n.state, target) < self.rewire_radius]

    def _steer(self, from_state: np.ndarray, to_state: np.ndarray,
               obstacles: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]:
        """Try steering from from_state toward to_state with candidate controls.

        Returns (final_state, trajectory, cost, controls_sequence) or None.
        """
        # Generate candidate (v, omega) pairs
        omegas = np.linspace(-self.omega_max, self.omega_max, self.num_steer_candidates)
        v = self.v_max  # always drive forward

        best = None
        best_dist = float("inf")

        for omega in omegas:
            traj, final = self._forward_simulate(from_state, v, omega, self.steer_steps)
            if not self._collision_free(traj, obstacles):
                continue
            d = self._distance(final, to_state)
            if d < best_dist:
                best_dist = d
                seg_cost = np.sum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1))
                controls = np.tile([v, omega], (self.steer_steps, 1))
                best = (final, traj, seg_cost, controls)

        return best

    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        obstacles: np.ndarray,
        seed: int = 0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Run RRT* and return (states, controls) for best path to goal.

        Args:
            start: [x, y, theta]
            goal: [goal_x, goal_y]
            obstacles: (N, 2) obstacle positions
        Returns:
            (states, controls) or None if no path found
        """
        rng = np.random.default_rng(seed)
        root = Node(start.copy(), cost=0.0)
        nodes = [root]
        goal_nodes = []

        for iteration in range(self.max_iterations):
            # Sample
            rand_state = self._sample_random(goal, rng)

            # Nearest
            nearest = self._nearest(nodes, rand_state)

            # Steer
            result = self._steer(nearest.state, rand_state, obstacles)
            if result is None:
                continue
            new_state, traj, seg_cost, controls = result
            new_cost = nearest.cost + seg_cost

            # RRT* rewiring: check nearby nodes for better parent
            near_nodes = self._near(nodes, new_state)
            best_parent = nearest
            best_cost = new_cost
            best_controls = controls

            for near_node in near_nodes:
                result2 = self._steer(near_node.state, new_state, obstacles)
                if result2 is None:
                    continue
                ns2, _, sc2, ctrl2 = result2
                if self._distance(ns2, new_state) < 0.5:  # close enough
                    candidate_cost = near_node.cost + sc2
                    if candidate_cost < best_cost:
                        best_parent = near_node
                        best_cost = candidate_cost
                        best_controls = ctrl2

            new_node = Node(new_state, parent=best_parent, cost=best_cost,
                            controls=best_controls)
            nodes.append(new_node)

            # Check if we reached the goal
            if np.linalg.norm(new_state[:2] - goal) < self.goal_radius:
                goal_nodes.append(new_node)
                # Early termination after finding several paths
                if len(goal_nodes) >= 5:
                    break

        if not goal_nodes:
            return None

        # Extract best path
        best_goal = min(goal_nodes, key=lambda n: n.cost)
        path_nodes = []
        node = best_goal
        while node is not None:
            path_nodes.append(node)
            node = node.parent
        path_nodes.reverse()

        # Build state and control arrays
        all_states = [path_nodes[0].state]
        all_controls = []
        for pn in path_nodes[1:]:
            if pn.controls is not None:
                # Re-simulate to get intermediate states
                traj, _ = self._forward_simulate(
                    all_states[-1],
                    pn.controls[0, 0], pn.controls[0, 1],
                    len(pn.controls)
                )
                all_states.extend(traj[1:].tolist())
                all_controls.extend(pn.controls.tolist())

        return np.array(all_states), np.array(all_controls)


class ProportionalController:
    """Fallback controller: attract to goal, repel from obstacles, with noise."""

    def __init__(
        self,
        v_max: float = 1.0,
        omega_max: float = 1.0,
        collision_radius: float = 0.3,
        obstacle_radius: float = 0.4,
        attract_gain: float = 1.5,
        repel_gain: float = 2.0,
        repel_dist: float = 2.0,
        noise_std: float = 0.15,
    ):
        self.v_max = v_max
        self.omega_max = omega_max
        self.collision_radius = collision_radius
        self.obstacle_radius = obstacle_radius
        self.attract_gain = attract_gain
        self.repel_gain = repel_gain
        self.repel_dist = repel_dist
        self.noise_std = noise_std

    def get_action(self, state: np.ndarray, goal: np.ndarray,
                   obstacles: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Compute control action [v, omega]."""
        x, y, theta = state

        # Attractive force toward goal
        dx_goal = goal[0] - x
        dy_goal = goal[1] - y
        desired_theta = np.arctan2(dy_goal, dx_goal)

        # Repulsive forces from obstacles
        repel_x, repel_y = 0.0, 0.0
        combined_r = self.collision_radius + self.obstacle_radius
        for obs_pos in obstacles:
            dx = x - obs_pos[0]
            dy = y - obs_pos[1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist < self.repel_dist and dist > 1e-6:
                strength = self.repel_gain * (1.0 / dist - 1.0 / self.repel_dist) / (dist**2)
                repel_x += strength * dx
                repel_y += strength * dy

        # Combine forces
        force_x = self.attract_gain * dx_goal + repel_x
        force_y = self.attract_gain * dy_goal + repel_y
        target_theta = np.arctan2(force_y, force_x)

        # Convert to controls
        angle_error = (target_theta - theta + np.pi) % (2 * np.pi) - np.pi
        omega = np.clip(2.0 * angle_error, -self.omega_max, self.omega_max)

        # Slow down when turning hard
        v = self.v_max * max(0.2, 1.0 - abs(angle_error) / np.pi)

        # Add noise for diversity
        v += rng.normal(0, self.noise_std * 0.3)
        omega += rng.normal(0, self.noise_std)

        v = np.clip(v, 0.0, self.v_max)
        omega = np.clip(omega, -self.omega_max, self.omega_max)

        return np.array([v, omega], dtype=np.float32)
