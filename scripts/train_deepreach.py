"""Train the DeepReach value function for obstacle avoidance.

Trains a SIREN network to solve the HJI PDE for a Dubins car
avoiding a single circular obstacle in relative coordinates.
"""

import sys
import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.deepreach_value import DeepReachValue, train_deepreach
from config import COLLISION_RADIUS


def visualize_value_function(model, device, save_path, theta=0.0):
    """Visualize V=0 contour in (x_rel, y_rel) space for fixed theta."""
    model.eval()

    grid_size = 200
    x = np.linspace(-3, 3, grid_size)
    y = np.linspace(-3, 3, grid_size)
    X, Y = np.meshgrid(x, y)

    states = np.stack([X.flatten(), Y.flatten(),
                       np.full(grid_size**2, theta)], axis=-1)
    states_t = torch.from_numpy(states).float().to(device)
    time_t = torch.ones(grid_size**2, 1, device=device) * model.time_horizon

    with torch.no_grad():
        V = model.value(states_t, time_t).cpu().numpy().reshape(grid_size, grid_size)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Heatmap
    im = axes[0].pcolormesh(X, Y, V, cmap="RdBu", shading="auto",
                            vmin=-1.5, vmax=1.5)
    axes[0].contour(X, Y, V, levels=[0.0], colors="black", linewidths=2)
    circle = plt.Circle((0, 0), model.collision_radius, fill=False,
                        color="red", linewidth=2, linestyle="--",
                        label=f"Collision radius ({model.collision_radius:.1f})")
    axes[0].add_patch(circle)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"V(x, y, θ={theta:.1f}, t={model.time_horizon:.1f})")
    axes[0].set_xlabel("x_rel")
    axes[0].set_ylabel("y_rel")
    axes[0].legend()
    plt.colorbar(im, ax=axes[0])

    # V=0 contour only
    axes[1].contour(X, Y, V, levels=[0.0], colors="blue", linewidths=2)
    axes[1].contourf(X, Y, V, levels=[-10, 0], colors=["red"], alpha=0.3)
    circle2 = plt.Circle((0, 0), model.collision_radius, fill=False,
                         color="red", linewidth=2, linestyle="--")
    axes[1].add_patch(circle2)
    axes[1].set_aspect("equal")
    axes[1].set_title("Unsafe region (V ≤ 0, red) vs collision radius (dashed)")
    axes[1].set_xlabel("x_rel")
    axes[1].set_ylabel("y_rel")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train DeepReach value function")
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--num_epochs", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--collision_radius", type=float, default=COLLISION_RADIUS,
                        help="Combined robot + obstacle radius")
    parser.add_argument("--time_horizon", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
    parser.add_argument("--log_interval", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"

    model = DeepReachValue(
        state_dim=3,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        collision_radius=args.collision_radius,
        time_horizon=args.time_horizon,
    )

    print(f"Training DeepReach value function on {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    model = train_deepreach(
        model,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        time_horizon=args.time_horizon,
        device=device,
        log_interval=args.log_interval,
    )

    # Save
    save_path = os.path.join(args.save_dir, "deepreach_value.pt")
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

    # Visualize
    vis_path = os.path.join(args.save_dir, "deepreach_value_contour.png")
    visualize_value_function(model, device, vis_path, theta=0.0)


if __name__ == "__main__":
    main()
