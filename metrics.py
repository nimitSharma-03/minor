import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric


def calculate_psnr(sr, hr):
    """
    sr, hr: tensors in range [0,1]
    """
    mse = torch.mean((sr - hr) ** 2)
    if mse == 0:
        return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


def calculate_ssim(sr, hr):
    """
    Compute SSIM for batch
    """
    sr = sr.detach().cpu().numpy()
    hr = hr.detach().cpu().numpy()

    ssim_total = 0

    for i in range(sr.shape[0]):
        sr_img = np.transpose(sr[i], (1, 2, 0))
        hr_img = np.transpose(hr[i], (1, 2, 0))

        ssim_total += ssim_metric(
            sr_img,
            hr_img,
            channel_axis=2,
            data_range=1.0
        )

    return ssim_total / sr.shape[0]