import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# Dense Block
# =========================
class DenseBlock(nn.Module):
    def __init__(self, channels, growth=32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels + growth, growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels + 2 * growth, growth, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels + 3 * growth, growth, 3, 1, 1)
        self.conv5 = nn.Conv2d(channels + 4 * growth, channels, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], 1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], 1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], 1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], 1))
        return x5 * 0.2 + x


# =========================
# RRDB Block
# =========================
class RRDB(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.db1 = DenseBlock(channels)
        self.db2 = DenseBlock(channels)
        self.db3 = DenseBlock(channels)

    def forward(self, x):
        return self.db3(self.db2(self.db1(x))) * 0.2 + x


# =========================
# Generator
# =========================
class ESRGAN(nn.Module):
    def __init__(self, num_blocks=4):  # small for CPU, scalable for GPU
        super().__init__()

        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)

        self.rrdb_blocks = nn.Sequential(
            *[RRDB(64) for _ in range(num_blocks)]
        )

        self.conv_trunk = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.conv_trunk(self.rrdb_blocks(fea))
        fea = fea + trunk
        out = self.conv_last(fea)
        return torch.clamp(out, 0.0, 1.0)


# =========================
# Discriminator
# =========================
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_c, out_c, stride):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, stride, 1),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.model = nn.Sequential(
            block(3, 64, 1),
            block(64, 64, 2),
            block(64, 128, 1),
            block(128, 128, 2),
            block(128, 256, 1),
            block(256, 256, 2),
            block(256, 512, 1),
            block(512, 512, 2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        return self.model(x)