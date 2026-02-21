import torch
from dataset import SRDataset
from models.generator import Generator
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import numpy as np

device = torch.device("cpu")

# Load validation dataset
val_dataset = SRDataset("data/val/LR", "data/val/HR")
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# Load trained model (last epoch = 10)
model = Generator().to(device)
model.load_state_dict(torch.load("checkpoints/model_epoch_10.pth"))
model.eval()

psnr_total = 0
ssim_total = 0
count = 0

with torch.no_grad():
    for lr, hr in val_loader:
        lr = lr.to(device)
        hr = hr.to(device)

        sr = model(lr)

        sr_np = sr.squeeze().permute(1, 2, 0).numpy()
        hr_np = hr.squeeze().permute(1, 2, 0).numpy()

        psnr_total += psnr(hr_np, sr_np, data_range=1.0)
        ssim_total += ssim(hr_np, sr_np, channel_axis=2, data_range=1.0)

        count += 1

print("Average PSNR:", psnr_total / count)
print("Average SSIM:", ssim_total / count)