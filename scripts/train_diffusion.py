"""Train the diffusion policy on expert demonstrations.

Loads demos from data/demos/, chunks into overlapping windows,
and trains the diffusion policy with MSE noise prediction loss.
"""

import sys
import os
import argparse
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.diffusion_policy import DiffusionPolicy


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

    # Set action normalization stats
    model.set_action_stats(
        torch.from_numpy(dataset.action_mean).to(device),
        torch.from_numpy(dataset.action_std).to(device),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    best_loss = float("inf")

    for epoch in range(args.num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for obs, actions in loader:
            obs = obs.to(device)
            actions = actions.to(device)

            loss, _, _ = model(obs, actions)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)

        if (epoch + 1) % args.log_interval == 0:
            print(f"Epoch {epoch+1}/{args.num_epochs} | "
                  f"Loss: {avg_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.2e}")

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
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
