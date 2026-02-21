import os
from PIL import Image

SCALE = 4  # Downscaling factor

def generate_lr(hr_folder, lr_folder):
    for img_name in os.listdir(hr_folder):
        hr_path = os.path.join(hr_folder, img_name)

        img = Image.open(hr_path).convert("RGB")
        width, height = img.size

        new_size = (width // SCALE, height // SCALE)
        lr_img = img.resize(new_size, Image.BICUBIC)

        lr_img.save(os.path.join(lr_folder, img_name))

    print(f"LR images generated for {hr_folder}")

generate_lr("data/train/HR", "data/train/LR")
generate_lr("data/val/HR", "data/val/LR")
generate_lr("data/test/HR", "data/test/LR")

print("All LR images generated successfully.")