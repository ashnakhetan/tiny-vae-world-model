import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

# -------- CONFIG --------
DATA_PATH = "data/dataset_final_frames.npy"
LATENT_DIM = 32
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# -----------------------


# ====== Dataset ======

class FrameDataset(Dataset):
    def __init__(self, path):
        self.data = np.load(path)  # (N, 64, 64)
        self.data = np.expand_dims(self.data, 1)  # (N, 1, 64, 64)
        # self.data = np.load(path)  # (N, 64, 64, 3)
        # print("Dataset loaded shape:", self.data.shape)
        # self.data = np.transpose(self.data, (0, 3, 1, 2))  # (N, 3, 64, 64)
        
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx], dtype=torch.float32)


# ====== Tiny VAE ======

class VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1),  # (64→32)
            # nn.Conv2d(3, 16, 4, stride=2, padding=1),  # (64→32)
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), # (32→16)
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), # (16→8)
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(64 * 8 * 8, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, 64 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), # (8→16)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), # (16→32)
            nn.ReLU(),
            # nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),   # (32→64)
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),   # (32→64)
            nn.Sigmoid(),  # output between 0–1
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.decoder_input(z)
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        return self.decode(z), mu, logvar


# ====== Loss ======

def vae_loss(x, x_recon, mu, logvar):
    # recon_loss = nn.functional.binary_cross_entropy(x_recon, x, reduction="mean")
    # kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    recon_loss = nn.functional.mse_loss(x_recon, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl


# ====== Training ======

def train():
    dataset = FrameDataset(DATA_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = VAE(LATENT_DIM).to(DEVICE)
    optim_ = optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for x in loader:
            x = x.to(DEVICE)

            x_recon, mu, logvar = model(x)
            loss = vae_loss(x, x_recon, mu, logvar)

            optim_.zero_grad()
            loss.backward()
            optim_.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS}  Loss={total_loss / len(dataset):.4f}")

    torch.save(model.state_dict(), "vae.pth")
    print("🎉 VAE saved to 'vae.pth'")


if __name__ == "__main__":
    train()
