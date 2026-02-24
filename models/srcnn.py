import torch
import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    """
    Improved SRCNN for Super Resolution
    - Residual Learning
    - Better initialization
    - Stable for higher PSNR / SSIM
    """

    def __init__(self, num_channels=3):
        super(SRCNN, self).__init__()

        # Feature extraction
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=4)
        
        # Non-linear mapping
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=2)
        
        # Reconstruction
        self.conv3 = nn.Conv2d(32, num_channels, kernel_size=5, padding=2)

        self.relu = nn.ReLU(inplace=True)

        self._initialize_weights()

    def forward(self, x):
        """
        Residual Learning:
        Instead of directly predicting HR,
        model learns residual (HR - LR)
        """
        residual = x

        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.conv3(out)

        # Add residual connection
        out = out + residual

        return out

    def _initialize_weights(self):
        """
        He Initialization for better convergence
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


# ------------------------------
# Utility function for loading
# ------------------------------

def build_srcnn(device="cpu"):
    model = SRCNN().to(device)
    return model