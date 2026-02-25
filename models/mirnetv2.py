import torch
import torch.nn as nn


class MIRNetV2(nn.Module):
    def __init__(self, scale_factor=2):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1)
        self.conv2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv3 = nn.Conv2d(64, 3 * (scale_factor ** 2), 3, 1, 1)
        self.ps = nn.PixelShuffle(scale_factor)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.ps(self.conv3(x))
        return x