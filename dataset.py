import os
import random
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class SRDataset(Dataset):
    def __init__(self, lr_dir, hr_dir, patch_size=256, scale_factor=4):
        self.hr_dir = hr_dir
        self.images = sorted(os.listdir(hr_dir))
        self.patch_size = patch_size
        self.scale_factor = scale_factor

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        # Load HR image
        hr = Image.open(os.path.join(self.hr_dir, img_name)).convert("RGB")

        width, height = hr.size

        # Ensure image is large enough
        if width < self.patch_size or height < self.patch_size:
            hr = hr.resize((self.patch_size, self.patch_size), Image.BICUBIC)
            width, height = hr.size

        # Random crop HR patch
        x = random.randint(0, width - self.patch_size)
        y = random.randint(0, height - self.patch_size)

        hr_patch = hr.crop((x, y, x + self.patch_size, y + self.patch_size))

        # Downscale to create LR
        lr_small = hr_patch.resize(
            (self.patch_size // self.scale_factor,
             self.patch_size // self.scale_factor),
            Image.BICUBIC
        )

        # Upscale back to HR size (SRCNN input)
        lr_patch = lr_small.resize(
            (self.patch_size, self.patch_size),
            Image.BICUBIC
        )

        # Convert to tensor
        lr_tensor = self.to_tensor(lr_patch)
        hr_tensor = self.to_tensor(hr_patch)

        return lr_tensor, hr_tensor