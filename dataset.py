import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class SRDataset(Dataset):
    def __init__(self, lr_dir, hr_dir):
        self.lr_dir = lr_dir
        self.hr_dir = hr_dir
        self.images = os.listdir(lr_dir)

        self.lr_transform = transforms.Compose([
            transforms.Resize((64, 64)),   # LR fixed size
            transforms.ToTensor()
        ])

        self.hr_transform = transforms.Compose([
            transforms.Resize((256, 256)),  # HR = 4x
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        lr = Image.open(os.path.join(self.lr_dir, img_name)).convert("RGB")
        hr = Image.open(os.path.join(self.hr_dir, img_name)).convert("RGB")

        lr = self.lr_transform(lr)
        hr = self.hr_transform(hr)

        return lr, hr