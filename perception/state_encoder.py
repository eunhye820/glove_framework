import torch
import torch.nn as nn


class StateEncoder(nn.Module):
    """관절 qpos + velocity → state token (B, D)."""

    def __init__(self, num_joints: int = 4, out_dim: int = 64):
        super().__init__()
        in_dim = num_joints * 2  # position + velocity
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, qpos: torch.Tensor, qvel: torch.Tensor) -> torch.Tensor:
        """
        qpos: (B, num_joints)
        qvel: (B, num_joints)
        """
        x = torch.cat([qpos, qvel], dim=-1)
        return self.mlp(x)
