# File: train_world_model.py

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ---------- CONFIG ----------
LATENT_PATH = "data/latents.npy"
ACTION_PATH = "data/dataset_final_actions.npy"
DONE_PATH   = "data/dataset_final_dones.npy"   # required for filtering transitions

LATENT_DIM = 32
HIDDEN = 64
BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ---------------------------


# ===== Dataset =====

class TransitionDataset(Dataset):
    def __init__(self, latents, actions, dones):
        """
        Only keep transitions where dones[t] == 0 (episode didn't reset).
        """
        self.latents = latents
        print(self.latents.shape)
        self.actions = actions
        print(self.actions.shape)
        self.dones = dones
        print(self.dones.shape)

        # find valid transitions: z_t -> z_{t+1} where no reset occurs
        self.valid_idxs = np.where(self.dones[:-1] == 0)[0]

    def __len__(self):
        return len(self.valid_idxs)

    def __getitem__(self, idx):
        t = self.valid_idxs[idx]
        z_t     = torch.tensor(self.latents[t],     dtype=torch.float32)
        a_t     = torch.tensor(self.actions[t],     dtype=torch.int64)
        z_next  = torch.tensor(self.latents[t + 1], dtype=torch.float32)
        return z_t, a_t, z_next


# ===== Tiny World Model =====

class WorldModel(nn.Module):
    def __init__(self, latent_dim, num_actions, hidden_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + num_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, z, a_onehot):
        x = torch.cat([z, a_onehot], dim=-1)
        return self.fc(x)


# ===== Main Training Routine =====

def train_world_model():
    # ----- Load data -----
    latents = np.load(LATENT_PATH)       # shape (N, LATENT_DIM)
    actions = np.load(ACTION_PATH)       # shape (N,)
    dones   = np.load(DONE_PATH)         # shape (N,)

    # ----- (Optional but recommended) Normalize latents -----
    z_mean = latents.mean(axis=0)
    z_std  = latents.std(axis=0) + 1e-6
    latents = (latents - z_mean) / z_std

    # Save normalization constants
    np.save("data/latent_mean.npy", z_mean)
    np.save("data/latent_std.npy", z_std)

    num_actions = np.max(actions) + 1  # detect automatically

    # ----- Dataset & DataLoader -----
    dataset = TransitionDataset(latents, actions, dones)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print(f"Loaded {len(dataset)} valid transitions (after filtering resets).")

    # ----- Model -----
    model = WorldModel(LATENT_DIM, num_actions, HIDDEN).to(DEVICE)
    optim_ = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss(reduction="mean")

    # ----- Training -----
    print("\n🚀 Training world model...")
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for z, a, z_next in loader:
            z      = z.to(DEVICE)
            z_next = z_next.to(DEVICE)

            # one-hot encode actions
            a_onehot = torch.nn.functional.one_hot(a, num_classes=num_actions).float().to(DEVICE)

            # forward pass
            z_pred = model(z, a_onehot)

            # loss
            loss = loss_fn(z_pred, z_next)

            optim_.zero_grad()
            loss.backward()
            optim_.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{EPOCHS}  Loss = {avg_loss:.6f}")

    # ----- Save model -----
    torch.save(model.state_dict(), "world_model.pth")
    print("\n🎉 World model saved → world_model.pth\n")


if __name__ == "__main__":
    train_world_model()
