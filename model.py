"""Shared model and synthetic dataset so both training scripts are
byte-for-byte comparable except for the migration changes."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    """Small regression MLP — stands in for any model, up to billion-scale."""

    def __init__(self, in_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_dataloader(n: int = 2048, in_dim: int = 16,
                    batch_size: int = 64) -> DataLoader:
    torch.manual_seed(0)
    x = torch.randn(n, in_dim)
    true_w = torch.randn(in_dim, 1)
    y = x @ true_w + 0.1 * torch.randn(n, 1)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
