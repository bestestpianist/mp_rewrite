"""
This is just a mini test NN to predict MW (re-labeled as MP_K for simplicity) using no fancy NN stuff.
"""

import torch
import torch.nn as nn


class miniNet(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        c, h, w = input_shape # (layers, atoms, bins)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(c*h*w, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x.squeeze(-1)  # remove trailing dimension


from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

# === Load dataset ===
from mp_data import MP_Dataset  # or adjust import path

dataset = MP_Dataset(
    data_dir="CSD_SD_npy_small",
    labels_csv="CSD_5000.csv"  # MW column renamed to MP_K
)
dataset.load_data()

# === DataLoader ===
loader = DataLoader(dataset, batch_size=128, num_workers=8, shuffle=True, pin_memory=True)

# === Model + training setup ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = miniNet(dataset.max_shape).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# === Training ===
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

for epoch in range(50):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = criterion(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1:02d}: Loss = {total_loss/len(loader):.6f}")
