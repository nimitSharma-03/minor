import torch
from models.generator import Generator
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

device = torch.device("cpu")

# Load trained model
model = Generator().to(device)
model.load_state_dict(torch.load("checkpoints/model_epoch_10.pth"))
model.eval()

# Choose one test image
img_name = os.listdir("data/test/LR")[49]

lr_path = os.path.join("data/test/LR", img_name)
hr_path = os.path.join("data/test/HR", img_name)

lr_image = Image.open(lr_path).convert("RGB")
hr_image = Image.open(hr_path).convert("RGB")

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

reverse_transform = transforms.ToPILImage()

lr_tensor = transform(lr_image).unsqueeze(0).to(device)

with torch.no_grad():
    sr_tensor = model(lr_tensor)

sr_image = reverse_transform(sr_tensor.squeeze().cpu())

# Plot comparison
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(lr_image)
plt.title("Low Resolution")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(sr_image)
plt.title("Super Resolution (Generated)")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(hr_image)
plt.title("Original High Resolution")
plt.axis("off")

plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/comparison.png")
plt.show()

print("Comparison saved in outputs/comparison.png")