import torch
import torch.nn as nn


class HAUNet(nn.Module):
    def __init__(self, scale_factor=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(64, 3 * (scale_factor ** 2), 3, 1, 1),
            nn.PixelShuffle(scale_factor)
        )

    def forward(self, x):
        return self.net(x)