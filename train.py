import torch
from torch.utils.data import DataLoader
from dataset import SRDataset
from models.generator import Generator
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os

device = torch.device("cpu")

# Dataset
train_dataset = SRDataset("data/train/LR", "data/train/HR")
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

# Model
model = Generator().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

epochs = 10  # Start small on CPU

for epoch in range(epochs):
    model.train()
    epoch_loss = 0

    loop = tqdm(train_loader)

    for lr, hr in loop:
        lr, hr = lr.to(device), hr.to(device)

        sr = model(lr)
        loss = criterion(sr, hr)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        loop.set_description(f"Epoch [{epoch+1}/{epochs}]")
        loop.set_postfix(loss=loss.item())

    print(f"Epoch {epoch+1} Loss: {epoch_loss/len(train_loader)}")

    torch.save(model.state_dict(), f"checkpoints/model_epoch_{epoch+1}.pth")

print("Training Completed.")