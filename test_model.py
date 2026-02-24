import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from PIL import Image

from models import SRCNN, ESRGAN, BSRGAN
from metrics import calculate_psnr, calculate_ssim

# ==========================================================
# Device
# ==========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================================================
# Model Selection
# ==========================================================

if len(sys.argv) > 1:
    MODEL_NAME = sys.argv[1].lower()
else:
    MODEL_NAME = "srcnn"

available_models = {
    "srcnn": SRCNN,
    "esrgan": ESRGAN,
    "bsrgan": BSRGAN
}

if MODEL_NAME not in available_models:
    raise ValueError(f"Invalid model. Choose from {list(available_models.keys())}")

# ==========================================================
# Load Model
# ==========================================================

model = available_models[MODEL_NAME]().to(device)
checkpoint_path = f"checkpoints/{MODEL_NAME}/best.pth"

if not os.path.exists(checkpoint_path):
    raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()

print(f"Loaded Best Model: {MODEL_NAME}")

# ==========================================================
# Load Test Image
# ==========================================================

# ==========================================================
# Automatically pick first test image
# ==========================================================

lr_folder = "data/test/LR"
hr_folder = "data/test/HR"

lr_images = os.listdir(lr_folder)

if len(lr_images) == 0:
    raise ValueError("No images found in test LR folder")

import random
img_name = random.choice(lr_images)

lr_path = os.path.join(lr_folder, img_name)
hr_path = os.path.join(hr_folder, img_name)

lr = Image.open(lr_path).convert("RGB")
hr = Image.open(hr_path).convert("RGB")

# Convert HR first
hr = np.array(hr).astype(np.float32) / 255.0
hr_height, hr_width = hr.shape[:2]

# Upscale LR to HR size (important for SRCNN)
lr = lr.resize((hr_width, hr_height), Image.BICUBIC)
lr = np.array(lr).astype(np.float32) / 255.0

lr_tensor = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).to(device)
hr_tensor = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).to(device)

# ==========================================================
# Generate SR
# ==========================================================

with torch.no_grad():
    sr_tensor = model(lr_tensor)
    sr_tensor = torch.clamp(sr_tensor, 0.0, 1.0)

sr = sr_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

# ==========================================================
# Metrics
# ==========================================================

psnr_value = calculate_psnr(sr_tensor, hr_tensor).item()
ssim_value = calculate_ssim(sr_tensor, hr_tensor)

print(f"PSNR: {psnr_value:.4f} dB")
print(f"SSIM: {ssim_value:.4f}")

# ==========================================================
# Save Output
# ==========================================================

os.makedirs("outputs", exist_ok=True)
output_image = (sr * 255).astype(np.uint8)
Image.fromarray(output_image).save(f"outputs/{MODEL_NAME}_output.png")

print(f"SR image saved to outputs/{MODEL_NAME}_output.png")

# ==========================================================
# Display
# ==========================================================

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.title("Low Resolution")
plt.imshow(lr)
plt.axis("off")

plt.subplot(1,3,2)
plt.title(f"Super Resolution\nPSNR: {psnr_value:.2f} dB | SSIM: {ssim_value:.3f}")
plt.imshow(sr)
plt.axis("off")

plt.subplot(1,3,3)
plt.title("High Resolution")
plt.imshow(hr)
plt.axis("off")

plt.tight_layout()
plt.show()