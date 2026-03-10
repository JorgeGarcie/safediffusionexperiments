"""Train the diffusion policy on expert demonstrations.

Loads demos from data/demos/, chunks into overlapping windows,
and trains the diffusion policy with MSE noise prediction loss.

Optionally adds a safety loss via a frozen DeepReach value function:
the Tweedie estimate of the clean trajectory is rolled out through
dynamics, and a softplus penalty is applied for unsafe waypoints.
"""

import sys
import os
import argparse
import glob
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.diffusion_policy import DiffusionPolicy, sinusoidal_embedding
from models.deepreach_value import DeepReachValue, MultiObstacleValue
from safety.dynamics import forward_rollout, evaluate_safety_along_trajectory, soft_min_safety
from config import COLLISION_RADIUS, SAFETY_MARGIN, DUBINS_DT, ACTION_CLAMP


class DemoDataset(Dataset):
    """Dataset of (observation, action_chunk) pairs from expert demos."""

    def __init__(self, demo_dir: str, horizon: int = 16, stride: int = 4):
        self.horizon = horizon
        self.observations = []
        self.action_chunks = []

        # Load all demos
        demo_files = sorted(glob.glob(os.path.join(demo_dir, "demo_*.npz")))
        if not demo_files:
            raise FileNotFoundError(f"No demos found in {demo_dir}")

        print(f"Loading {len(demo_files)} demos...")
        all_actions = []

        for f in demo_files:
            data = np.load(f)
            obs = data["observations"]    # (T, 17)
            acts = data["actions"]         # (T, 2)
            all_actions.append(acts)

            T = len(acts)
            if T < horizon:
                continue

            # Chunk into overlapping windows
            for start in range(0, T - horizon + 1, stride):
                self.observations.append(obs[start].astype(np.float32))
                self.action_chunks.append(
                    acts[start:start + horizon].astype(np.float32))

        self.observations = np.array(self.observations)
        self.action_chunks = np.array(self.action_chunks)

        # Compute action statistics for normalization
        all_actions = np.concatenate(all_actions, axis=0)
        self.action_mean = all_actions.mean(axis=0).astype(np.float32)
        self.action_std = all_actions.std(axis=0).astype(np.float32)
        self.action_std = np.maximum(self.action_std, 1e-6)

        print(f"Dataset: {len(self)} chunks from {len(demo_files)} demos")
        print(f"Action mean: {self.action_mean}, std: {self.action_std}")

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.observations[idx]),
            torch.from_numpy(self.action_chunks[idx]),
        )


def load_value_function(checkpoint_path, device):
    """Load frozen DeepReach value function for safety loss."""
    model = DeepReachValue(
        state_dim=3, hidden_dim=512, num_layers=3,
        collision_radius=COLLISION_RADIUS,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device,
                                     weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    multi_value = MultiObstacleValue(model)
    multi_value.eval()
    return multi_value


@torch.enable_grad()
def compute_safety_loss(model, value_fn, obs, noisy_actions, noise_pred, t,
                        safety_margin=SAFETY_MARGIN, dt=DUBINS_DT, max_t=25,
                        guidance_step=0.1):
    """Compute safety loss by distilling classifier guidance into noise targets.

    Instead of backpropping through the full Tweedie → dynamics → V chain
    (which has vanishing gradients due to dt=0.05 scaling and long chains),
    we compute a safety-corrected noise target directly:

    1. Tweedie estimate x0_pred (detached from noise network)
    2. Compute dV/dx0 via rollout + value function (clean, direct gradient)
    3. x0_safe = x0_pred + step * normalized_grad  (safety-improved trajectory)
    4. eps_safe = (x_t - sqrt(αbar)*x0_safe) / sqrt(1-αbar)  (target noise)
    5. Loss = MSE(noise_pred, eps_safe)  (direct, well-scaled gradient)

    This gives the noise network a clear signal: predict noise that produces
    safe trajectories, without needing to backprop through the long chain.

    Args:
        model: DiffusionPolicy
        value_fn: frozen MultiObstacleValue
        obs: (B, 17) observations
        noisy_actions: (B, H*action_dim) noisy action sequence
        noise_pred: (B, H*action_dim) predicted noise (attached to graph)
        t: (B,) diffusion timesteps
        safety_margin: target safety margin for value function
        dt: dynamics timestep
        max_t: only compute safety loss for t < max_t
        guidance_step: step size for x0 correction
    Returns:
        safety_loss: scalar
    """
    # Filter to low-noise samples where Tweedie estimate is meaningful
    low_noise_mask = t < max_t
    if not low_noise_mask.any():
        return torch.tensor(0.0, device=obs.device, requires_grad=True)

    obs_f = obs[low_noise_mask]
    noisy_f = noisy_actions[low_noise_mask]
    noise_pred_f = noise_pred[low_noise_mask]
    t_f = t[low_noise_mask]

    B = obs_f.shape[0]
    H = model.horizon

    alpha_bar = model.alphas_cumprod[t_f].unsqueeze(-1)  # (B, 1)
    sqrt_ab = torch.sqrt(alpha_bar)
    sqrt_1mab = torch.sqrt(1 - alpha_bar)

    # --- Step 1: Tweedie estimate (detached from noise network) ---
    with torch.no_grad():
        x0_pred = (noisy_f - sqrt_1mab * noise_pred_f) / sqrt_ab
        x0_pred = torch.clamp(x0_pred, -ACTION_CLAMP, ACTION_CLAMP)

    # --- Step 2: Compute safety gradient dV/dx0 directly ---
    x0 = x0_pred.detach().requires_grad_(True)

    # Denormalize and clamp
    actions_pred = x0.reshape(B, H, model.action_dim)
    actions_denorm = model.denormalize_actions(actions_pred)
    v_clamped = torch.clamp(actions_denorm[..., 0], 0.0, 1.0)
    omega_clamped = torch.clamp(actions_denorm[..., 1], -1.0, 1.0)
    actions_denorm = torch.stack([v_clamped, omega_clamped], dim=-1)

    # Extract robot state and obstacle info from observation
    robot_state = obs_f[:, :3]
    obstacle_pos = obs_f[:, 5:11].reshape(B, 3, 2)
    obstacle_vel = obs_f[:, 11:17].reshape(B, 3, 2)

    # Forward rollout
    trajectory = forward_rollout(robot_state, actions_denorm, dt=dt)

    # Evaluate safety along trajectory
    values, min_val = evaluate_safety_along_trajectory(
        trajectory, obstacle_pos, value_fn,
        time_horizon=1.0, dt=dt,
        obstacle_velocities=obstacle_vel,
    )

    # Soft-min weighting: focus gradient on most unsafe waypoints
    weighted_value = soft_min_safety(values)  # (B,)

    # Gradient of weighted value w.r.t. x0 (direction that increases safety)
    grad_x0 = torch.autograd.grad(weighted_value.sum(), x0)[0]  # (B, H*action_dim)

    # Normalize gradient (prevent overshooting)
    grad_norm = grad_x0.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    grad_x0 = grad_x0 / grad_norm

    # --- Step 3: Safety-corrected x0 ---
    # Always push toward more safety — the normalized gradient gives direction,
    # guidance_step controls how far to push.
    x0_safe = torch.clamp(x0_pred + guidance_step * grad_x0, -ACTION_CLAMP, ACTION_CLAMP)

    # --- Step 4: Convert x0_safe to noise target ---
    # x_t = sqrt(αbar) * x0 + sqrt(1-αbar) * eps
    # => eps_safe = (x_t - sqrt(αbar) * x0_safe) / sqrt(1-αbar)
    eps_safe = (noisy_f.detach() - sqrt_ab * x0_safe) / sqrt_1mab

    # --- Step 5: MSE loss in noise space (direct, well-scaled gradient) ---
    safety_loss = F.mse_loss(noise_pred_f, eps_safe.detach())

    return safety_loss


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    dataset = DemoDataset(args.demo_dir, horizon=args.horizon, stride=args.stride)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True)

    # Create model
    model = DiffusionPolicy(
        obs_dim=args.obs_dim,
        action_dim=args.action_dim,
        horizon=args.horizon,
        num_diffusion_steps=args.num_diffusion_steps,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
    ).to(device)

    # Load pretrained checkpoint for fine-tuning
    if args.pretrained_ckpt and os.path.exists(args.pretrained_ckpt):
        ckpt = torch.load(args.pretrained_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded pretrained model from {args.pretrained_ckpt}")

    # Set action normalization stats
    model.set_action_stats(
        torch.from_numpy(dataset.action_mean).to(device),
        torch.from_numpy(dataset.action_std).to(device),
    )

    # Load frozen value function for safety loss
    value_fn = None
    if args.safety_lambda > 0:
        deepreach_ckpt = args.deepreach_ckpt
        if deepreach_ckpt is None:
            deepreach_ckpt = os.path.join(args.save_dir, "deepreach_value.pt")
        if os.path.exists(deepreach_ckpt):
            value_fn = load_value_function(deepreach_ckpt, device)
            print(f"Loaded DeepReach value function for safety loss (lambda={args.safety_lambda})")
        else:
            print(f"WARNING: DeepReach checkpoint not found at {deepreach_ckpt}, "
                  f"training without safety loss")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    best_loss = float("inf")

    for epoch in range(args.num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_noise_loss = 0.0
        epoch_safety_loss = 0.0
        num_batches = 0

        for obs, actions in loader:
            obs = obs.to(device)
            actions = actions.to(device)
            B = obs.shape[0]

            # -- Noise prediction loss (standard DDPM) --
            actions_flat = actions.reshape(B, -1)
            actions_norm = model.normalize_actions(
                actions_flat.reshape(B, model.horizon, model.action_dim)
            ).reshape(B, -1)

            t = torch.randint(0, model.T, (B,), device=device)
            noise = torch.randn_like(actions_norm)
            noisy_actions = model.q_sample(actions_norm, t, noise)

            t_embed = sinusoidal_embedding(t, model.noise_net.time_embed_dim)
            noise_pred = model.noise_net(obs, noisy_actions, t_embed)

            noise_loss = F.mse_loss(noise_pred, noise)

            # -- Safety loss (via Tweedie + rollout + value function) --
            safety_loss = torch.tensor(0.0, device=device)
            if value_fn is not None and args.safety_lambda > 0:
                safety_loss = compute_safety_loss(
                    model, value_fn, obs, noisy_actions, noise_pred, t,
                    safety_margin=args.safety_margin,
                    guidance_step=args.guidance_step,
                )

            loss = noise_loss + args.safety_lambda * safety_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_noise_loss += noise_loss.item()
            epoch_safety_loss += safety_loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)
        avg_noise = epoch_noise_loss / max(num_batches, 1)
        avg_safety = epoch_safety_loss / max(num_batches, 1)

        if (epoch + 1) % args.log_interval == 0:
            log_msg = (f"Epoch {epoch+1}/{args.num_epochs} | "
                       f"Loss: {avg_loss:.6f} (noise: {avg_noise:.6f}")
            if value_fn is not None:
                log_msg += f", safety: {avg_safety:.6f}"
            log_msg += f") | LR: {scheduler.get_last_lr()[0]:.2e}"
            print(log_msg)

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = os.path.join(args.save_dir, "diffusion_policy_best.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "loss": avg_loss,
                "action_mean": dataset.action_mean,
                "action_std": dataset.action_std,
                "args": vars(args),
            }, save_path)

    # Save final model
    save_path = os.path.join(args.save_dir, "diffusion_policy_final.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": args.num_epochs,
        "loss": avg_loss,
        "action_mean": dataset.action_mean,
        "action_std": dataset.action_std,
        "args": vars(args),
    }, save_path)
    print(f"Final model saved to {save_path}")
    print(f"Best loss: {best_loss:.6f}")

    return model


def main():
    parser = argparse.ArgumentParser(description="Train diffusion policy")
    parser.add_argument("--demo_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "data", "demos"))
    parser.add_argument("--save_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    parser.add_argument("--obs_dim", type=int, default=17)
    parser.add_argument("--action_dim", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--num_diffusion_steps", type=int, default=100)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_blocks", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_epochs", type=int, default=200)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    # Safety-aware training
    parser.add_argument("--safety_lambda", type=float, default=0.0,
                        help="Weight for safety loss (0 = no safety loss)")
    parser.add_argument("--safety_margin", type=float, default=SAFETY_MARGIN,
                        help="Safety margin for softplus penalty")
    parser.add_argument("--deepreach_ckpt", type=str, default=None,
                        help="Path to DeepReach value function checkpoint")
    parser.add_argument("--pretrained_ckpt", type=str, default=None,
                        help="Path to pretrained diffusion policy for fine-tuning")
    parser.add_argument("--guidance_step", type=float, default=0.1,
                        help="Step size for safety x0 correction")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
