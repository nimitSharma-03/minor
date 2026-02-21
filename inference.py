import torch
from models.generator import Generator
from PIL import Image
import torchvision.transforms as transforms
import os

device = torch.device("cpu")

model = Generator().to(device)
model.load_state_dict(torch.load("checkpoints/model_epoch_10.pth"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

reverse_transform = transforms.ToPILImage()

# Pick one test image
lr_path = "data/test/LR/" + os.listdir("data/test/LR")[0]

lr_image = Image.open(lr_path).convert("RGB")
lr_tensor = transform(lr_image).unsqueeze(0).to(device)

with torch.no_grad():
    sr_tensor = model(lr_tensor)

sr_image = reverse_transform(sr_tensor.squeeze().cpu())

# Save output
os.makedirs("outputs", exist_ok=True)
sr_image.save("outputs/sample_sr_output.png")

print("SR output saved in outputs/sample_sr_output.png")