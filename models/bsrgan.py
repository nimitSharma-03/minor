import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1)
        )

    def forward(self, x):
        return x + self.block(x) * 0.2


class BSRGAN(nn.Module):
    def __init__(self, scale_factor=2, num_blocks=4):
        super().__init__()

        self.scale_factor = scale_factor

        self.head = nn.Conv2d(3, 64, 3, 1, 1)

        self.body = nn.Sequential(
            *[ResidualBlock(64) for _ in range(num_blocks)]
        )

        # Upsampling layers
        up_layers = []
        for _ in range(int(scale_factor / 2)):
            up_layers += [
                nn.Conv2d(64, 256, 3, 1, 1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True)
            ]

        self.upsample = nn.Sequential(*up_layers)

        self.tail = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        fea = self.head(x)
        fea = self.body(fea)
        fea = self.upsample(fea)
        out = self.tail(fea)
        return out