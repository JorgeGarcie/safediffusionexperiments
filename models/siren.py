"""Standalone SIREN (Sinusoidal Representation Network) for HJI PDE solving.

SIREN uses sin activations with special initialization to represent
complex signals. Used here as the backbone for DeepReach value functions.

Reference: Sitzmann et al., "Implicit Neural Representations with
Periodic Activation Functions", NeurIPS 2020.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class SineLayer(nn.Module):
    """Linear layer followed by sin activation with special init."""

    def __init__(self, in_features: int, out_features: int,
                 is_first: bool = False, omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features

        self.linear = nn.Linear(in_features, out_features)
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
            else:
                bound = np.sqrt(6.0 / self.in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SIREN(nn.Module):
    """SIREN network for approximating V(x, t).

    Input: (batch, in_dim) where in_dim = state_dim + 1 (for time)
    Output: (batch, out_dim)
    """

    def __init__(
        self,
        in_dim: int = 4,       # state_dim + 1 (time)
        out_dim: int = 1,
        hidden_dim: int = 512,
        num_layers: int = 3,
        omega_0: float = 30.0,
        omega_hidden: float = 30.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        layers = []
        # First layer
        layers.append(SineLayer(in_dim, hidden_dim, is_first=True, omega_0=omega_0))
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(SineLayer(hidden_dim, hidden_dim, is_first=False,
                                    omega_0=omega_hidden))
        self.net = nn.Sequential(*layers)

        # Final linear layer (no sin activation)
        self.final_layer = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            bound = np.sqrt(6.0 / hidden_dim) / omega_hidden
            self.final_layer.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, in_dim) — concatenated [state, time]
        Returns:
            (batch, out_dim)
        """
        h = self.net(x)
        return self.final_layer(h)
