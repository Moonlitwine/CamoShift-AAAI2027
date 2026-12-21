from __future__ import annotations

import torch
import torch.nn as nn


class RGB2IRAdapter(nn.Module):
    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, patch_rgb: torch.Tensor) -> torch.Tensor:
        if patch_rgb.dim() == 3:
            patch_rgb = patch_rgb.unsqueeze(0)
        if patch_rgb.dim() != 4 or patch_rgb.shape[1] != 3:
            raise ValueError(f"Expected [B, 3, H, W] RGB tensor, got {tuple(patch_rgb.shape)}")

        b, _, h, w = patch_rgb.shape
        pixels = patch_rgb.permute(0, 2, 3, 1).reshape(-1, 3)
        ir_vals = self.net(pixels)
        return ir_vals.reshape(b, h, w, 1).permute(0, 3, 1, 2).contiguous()
