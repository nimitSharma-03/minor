import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================================
# Layer Normalization for 2D feature maps
# ==========================================================

class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        return x


# ==========================================================
# Feed Forward Network
# ==========================================================

class FeedForward(nn.Module):
    def __init__(self, dim, expansion=4):
        super().__init__()
        hidden_dim = dim * expansion
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 1)
        )

    def forward(self, x):
        return self.net(x)


# ==========================================================
# Multi-Head Self Attention
# ==========================================================

class Attention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        q = q.reshape(B, self.heads, C // self.heads, H * W)
        k = k.reshape(B, self.heads, C // self.heads, H * W)
        v = v.reshape(B, self.heads, C // self.heads, H * W)

        attn = torch.matmul(q.transpose(-2, -1), k) * self.scale
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v.transpose(-2, -1))
        out = out.transpose(-2, -1).reshape(B, C, H, W)

        return self.proj(out)


# ==========================================================
# Transformer Block
# ==========================================================

class TransformerBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = Attention(dim)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = FeedForward(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# ==========================================================
# Restormer SR Model
# ==========================================================

class Restormer(nn.Module):
    def __init__(self, in_channels=3, dim=48, num_blocks=6, scale_factor=2):
        super().__init__()

        # Patch embedding
        self.embed = nn.Conv2d(in_channels, dim, 3, padding=1)

        # Transformer blocks
        self.blocks = nn.Sequential(
            *[TransformerBlock(dim) for _ in range(num_blocks)]
        )

        # Reconstruction
        self.reconstruct = nn.Conv2d(dim, dim, 3, padding=1)

        # Upsampling
        self.upsample = nn.Sequential(
            nn.Conv2d(dim, dim * (scale_factor ** 2), 3, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.Conv2d(dim, 3, 3, padding=1)
        )

    def forward(self, x):
        feat = self.embed(x)
        feat = self.blocks(feat)
        feat = self.reconstruct(feat)
        out = self.upsample(feat)
        return out