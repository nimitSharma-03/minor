import torch
import torch.nn as nn
import torch.nn.functional as F
from .esrgan import RRDB

class BSRGAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(64) for _ in range(16)])
        self.tail = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)
        x = self.head(x)
        x = self.body(x)
        return self.tail(x)