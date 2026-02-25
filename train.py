import torch
from torch.utils.data import DataLoader
from dataset import SRDataset
from models import SRCNN, ESRGAN, BSRGAN, Restormer
from metrics import calculate_psnr, calculate_ssim
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import sys

# ==========================================================
# Device
# ==========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================================================
# Available Models
# ==========================================================
available_models = {
    "srcnn": SRCNN,
    "esrgan": ESRGAN,
    "bsrgan": BSRGAN,
    "restormer": Restormer
}

# ==========================================================
# Model Selection
# ==========================================================
if len(sys.argv) > 1:
    MODEL_NAME = sys.argv[1].lower()
else:
    MODEL_NAME = "srcnn"

if MODEL_NAME == "all":
    models_to_run = list(available_models.keys())
else:
    if MODEL_NAME not in available_models:
        raise ValueError(
            f"Invalid model name. Available models: {list(available_models.keys())}"
        )
    models_to_run = [MODEL_NAME]

# ==========================================================
# Dataset
# ==========================================================
train_dataset = SRDataset("data/train/LR", "data/train/HR")
val_dataset = SRDataset("data/val/LR", "data/val/HR")

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# ==========================================================
# Training Configuration
# ==========================================================
epochs = 10
learning_rate = 1e-4

# ==========================================================
# Training Loop
# ==========================================================
for name in models_to_run:

    print("\n" + "=" * 60)
    print(f"Running Model: {name}")
    print("=" * 60)

    os.makedirs(f"checkpoints/{name}", exist_ok=True)

    best_psnr = 0
    best_ssim = 0

    # ======================================================
    # ==================== ESRGAN ==========================
    # ======================================================
    if name == "esrgan":

        from models.esrgan import Discriminator

        generator = ESRGAN().to(device)
        discriminator = Discriminator().to(device)

        adversarial_loss = nn.BCEWithLogitsLoss()
        content_loss = nn.L1Loss()

        optimizer_G = optim.Adam(generator.parameters(), lr=learning_rate)
        optimizer_D = optim.Adam(discriminator.parameters(), lr=learning_rate)

        for epoch in range(epochs):

            generator.train()
            discriminator.train()

            for lr, hr in tqdm(train_loader, desc=f"{name} Epoch [{epoch+1}/{epochs}]"):

                lr, hr = lr.to(device), hr.to(device)

                # Train Generator
                for p in discriminator.parameters():
                    p.requires_grad = False

                optimizer_G.zero_grad()
                sr = generator(lr)

                valid = torch.ones_like(discriminator(sr))
                g_content = content_loss(sr, hr)
                g_adv = adversarial_loss(discriminator(sr), valid)
                g_loss = g_content + 1e-3 * g_adv

                g_loss.backward()
                optimizer_G.step()

                # Train Discriminator
                for p in discriminator.parameters():
                    p.requires_grad = True

                optimizer_D.zero_grad()
                real_loss = adversarial_loss(discriminator(hr), torch.ones_like(discriminator(hr)))
                fake_loss = adversarial_loss(discriminator(sr.detach()), torch.zeros_like(discriminator(sr)))
                d_loss = (real_loss + fake_loss) / 2

                d_loss.backward()
                optimizer_D.step()

            # ================= VALIDATION =================
            generator.eval()
            val_psnr, val_ssim, count = 0, 0, 0

            with torch.no_grad():
                for lr, hr in val_loader:
                    lr, hr = lr.to(device), hr.to(device)
                    sr = generator(lr)

                    psnr_val = calculate_psnr(sr, hr)
                    ssim_val = calculate_ssim(sr, hr)

                    if isinstance(psnr_val, torch.Tensor):
                        psnr_val = psnr_val.item()
                    if isinstance(ssim_val, torch.Tensor):
                        ssim_val = ssim_val.item()

                    val_psnr += psnr_val
                    val_ssim += ssim_val
                    count += 1

            val_psnr /= count
            val_ssim /= count

            print(f"\nEpoch {epoch+1}")
            print(f"PSNR: {val_psnr:.4f} dB")
            print(f"SSIM: {val_ssim:.4f}")

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_ssim = val_ssim
                torch.save(generator.state_dict(),
                           f"checkpoints/{name}/best.pth")
                print("Best ESRGAN model saved.")

        print("\nFinal Best Results:")
        print(f"Best PSNR: {best_psnr:.4f} dB")
        print(f"Best SSIM: {best_ssim:.4f}")

    # ======================================================
    # ========== OTHER MODELS ==============================
    # ======================================================
    else:

        model = available_models[name]().to(device)
        criterion = nn.L1Loss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        for epoch in range(epochs):

            model.train()

            for lr, hr in tqdm(train_loader, desc=f"{name} Epoch [{epoch+1}/{epochs}]"):

                lr, hr = lr.to(device), hr.to(device)

                sr = model(lr)
                loss = criterion(sr, hr)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # ================= VALIDATION =================
            model.eval()
            val_psnr, val_ssim, count = 0, 0, 0

            with torch.no_grad():
                for lr, hr in val_loader:
                    lr, hr = lr.to(device), hr.to(device)
                    sr = model(lr)

                    psnr_val = calculate_psnr(sr, hr)
                    ssim_val = calculate_ssim(sr, hr)

                    if isinstance(psnr_val, torch.Tensor):
                        psnr_val = psnr_val.item()
                    if isinstance(ssim_val, torch.Tensor):
                        ssim_val = ssim_val.item()

                    val_psnr += psnr_val
                    val_ssim += ssim_val
                    count += 1

            val_psnr /= count
            val_ssim /= count

            print(f"\nEpoch {epoch+1}")
            print(f"PSNR: {val_psnr:.4f} dB")
            print(f"SSIM: {val_ssim:.4f}")

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_ssim = val_ssim
                torch.save(model.state_dict(),
                           f"checkpoints/{name}/best.pth")
                print("Best model saved.")

        print("\nFinal Best Results:")
        print(f"Best PSNR: {best_psnr:.4f} dB")
        print(f"Best SSIM: {best_ssim:.4f}")

print("\nTraining Completed Successfully.")