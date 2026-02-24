import torch
from torch.utils.data import DataLoader
from dataset import SRDataset
from models import SRCNN, ESRGAN, BSRGAN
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
    "bsrgan": BSRGAN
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

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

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

        best_psnr = 0

        for epoch in range(epochs):

            generator.train()
            discriminator.train()

            loop = tqdm(train_loader, desc=f"{name} Epoch [{epoch+1}/{epochs}]")

            for lr, hr in loop:

                lr = lr.to(device)
                hr = hr.to(device)

                valid = torch.ones((lr.size(0), 1), device=device)
                fake = torch.zeros((lr.size(0), 1), device=device)

                # ---- Train Generator ----
                optimizer_G.zero_grad()
                sr = generator(lr)

                g_content = content_loss(sr, hr)
                g_adv = adversarial_loss(discriminator(sr), valid)
                g_loss = g_content + 1e-3 * g_adv

                g_loss.backward()
                optimizer_G.step()

                # ---- Train Discriminator ----
                optimizer_D.zero_grad()

                real_loss = adversarial_loss(discriminator(hr), valid)
                fake_loss = adversarial_loss(discriminator(sr.detach()), fake)

                d_loss = (real_loss + fake_loss) / 2
                d_loss.backward()
                optimizer_D.step()

                loop.set_postfix(
                    G_loss=f"{g_loss.item():.4f}",
                    D_loss=f"{d_loss.item():.4f}"
                )

            # ================= VALIDATION =================

            generator.eval()
            val_psnr = 0
            val_ssim = 0
            count = 0

            with torch.no_grad():
                for lr, hr in val_loader:
                    lr = lr.to(device)
                    hr = hr.to(device)
                    sr = generator(lr)

                    val_psnr += calculate_psnr(sr, hr).item()
                    val_ssim += calculate_ssim(sr, hr)
                    count += 1

            val_psnr /= count
            val_ssim /= count

            print(f"\n{name} | Epoch {epoch+1}/{epochs}")
            print(f"Validation PSNR: {val_psnr:.4f} dB")
            print(f"Validation SSIM: {val_ssim:.4f}")

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save(generator.state_dict(),
                           f"checkpoints/{name}/best.pth")
                print("Best ESRGAN model saved.")

        print(f"\nFinished training {name}. Best PSNR: {best_psnr:.4f} dB")

    # ======================================================
    # =========== OTHER MODELS (SRCNN / BSRGAN) ============
    # ======================================================

    else:

        model = available_models[name]().to(device)
        criterion = nn.L1Loss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        best_psnr = 0

        for epoch in range(epochs):

            model.train()
            epoch_loss = 0.0

            loop = tqdm(train_loader, desc=f"{name} Epoch [{epoch+1}/{epochs}]")

            for lr, hr in loop:
                lr = lr.to(device)
                hr = hr.to(device)

                sr = model(lr)
                loss = criterion(sr, hr)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                loop.set_postfix(loss=f"{loss.item():.4f}")

            avg_loss = epoch_loss / len(train_loader)

            model.eval()
            val_psnr = 0
            val_ssim = 0
            count = 0

            with torch.no_grad():
                for lr, hr in val_loader:
                    lr = lr.to(device)
                    hr = hr.to(device)

                    sr = model(lr)

                    val_psnr += calculate_psnr(sr, hr).item()
                    val_ssim += calculate_ssim(sr, hr)
                    count += 1

            val_psnr /= count
            val_ssim /= count

            print(f"\n{name} | Epoch {epoch+1}/{epochs}")
            print(f"Avg Train Loss: {avg_loss:.6f}")
            print(f"Validation PSNR: {val_psnr:.4f} dB")
            print(f"Validation SSIM: {val_ssim:.4f}")

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save(model.state_dict(),
                           f"checkpoints/{name}/best.pth")
                print("Best model saved.")

        print(f"\nFinished training {name}. Best PSNR: {best_psnr:.4f} dB")

print("\nTraining Completed Successfully.")