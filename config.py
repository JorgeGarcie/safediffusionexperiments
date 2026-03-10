"""
Single source of truth for all shared constants and hyperparameters.

Golden Principle #1: Every numeric constant that appears in more than one file
must live here. See docs/GOLDEN_PRINCIPLES.md.
"""

# --- Dubins Car Physics ---
DUBINS_DT = 0.05  # Integration timestep (seconds)
VELOCITY_RANGE = (0.0, 1.0)  # (min, max) linear velocity
OMEGA_RANGE = (-1.0, 1.0)  # (min, max) angular velocity

# --- Safety ---
COLLISION_RADIUS = 0.7  # Robot radius + obstacle radius (combined)
SAFETY_MARGIN = 0.05  # V threshold above zero for "safely clear"
NUM_OBSTACLES = 3  # Default number of dynamic obstacles

# --- Observation Layout ---
# obs = [x, y, theta, goal_x, goal_y, obs1_x, obs1_y, obs2_x, obs2_y, ..., vel1_x, vel1_y, ...]
ROBOT_STATE_DIM = 3  # (x, y, theta)
GOAL_DIM = 2  # (goal_x, goal_y)
OBS_PER_OBSTACLE = 4  # (pos_x, pos_y, vel_x, vel_y)


def obs_dim(num_obstacles=NUM_OBSTACLES):
    """Total observation dimension for given number of obstacles."""
    return ROBOT_STATE_DIM + GOAL_DIM + num_obstacles * OBS_PER_OBSTACLE


def parse_obs(obs, num_obstacles=NUM_OBSTACLES):
    """
    Extract structured fields from flat observation tensor.

    Args:
        obs: (B, obs_dim) or (obs_dim,) tensor
    Returns:
        dict with keys: robot_state, goal, obstacle_positions, obstacle_velocities
    """
    if obs.dim() == 1:
        obs = obs.unsqueeze(0)

    pos_start = ROBOT_STATE_DIM + GOAL_DIM
    vel_start = pos_start + num_obstacles * 2

    return {
        "robot_state": obs[:, :ROBOT_STATE_DIM],
        "goal": obs[:, ROBOT_STATE_DIM:pos_start],
        "obstacle_positions": obs[:, pos_start:vel_start].reshape(-1, num_obstacles, 2),
        "obstacle_velocities": obs[:, vel_start:vel_start + num_obstacles * 2].reshape(-1, num_obstacles, 2),
    }


# --- Diffusion ---
DIFFUSION_STEPS = 100  # Total noising steps
DDIM_STEPS = 20  # Inference steps (faster)
HORIZON = 16  # Action chunk length
EXECUTE_STEPS = 4  # Steps to execute before re-planning (receding horizon)
BETA_START = 1e-4
BETA_END = 0.02
ACTION_CLAMP = 3.0  # Clamp normalized actions to [-ACTION_CLAMP, ACTION_CLAMP]

# --- Safety Methods ---
SOFTMIN_TEMPERATURE = 0.1  # Temperature for soft-min safety weighting
ALM_RHO = 1.0  # Augmented Lagrangian penalty coefficient
ALM_ALPHA = 0.5  # ALM gradient step size
MPPI_NUM_SAMPLES = 64  # Parallel trajectory samples
MPPI_TEMPERATURE = 10.0  # MPPI softmax temperature (higher = more exploitative)
PROJECTION_STEP_SIZE = 0.1  # Gradient ascent step for projection
PROJECTION_MAX_ITER = 10  # Max projection iterations

# --- Training ---
TRAIN_BATCH_SIZE = 256
TRAIN_LR = 1e-4
TRAIN_EPOCHS = 200
DEEPREACH_EPOCHS = 5000
DEEPREACH_BATCH_SIZE = 4096
DEEPREACH_LR = 2e-5
TERMINAL_LOSS_WEIGHT = 10.0  # Weight for t=0 boundary condition in HJI loss

# --- Checkpoints ---
POLICY_CHECKPOINT = "checkpoints/diffusion_policy_best.pt"
VALUE_CHECKPOINT = "checkpoints/deepreach_value.pt"
