# File: check_world_model.py
import numpy as np
import torch
from train_world_model import WorldModel
from train_vae import VAE, LATENT_DIM
import matplotlib.pyplot as plt

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

latents = np.load("data/latents.npy")
actions = np.load("data/actions.npy")
num_actions = np.max(actions) + 1

wm = WorldModel(LATENT_DIM, num_actions, hidden_dim=64).to(DEVICE)
wm.load_state_dict(torch.load("world_model.pth", map_location=DEVICE))
wm.eval()

# pick a random transition
i = np.random.randint(0, len(latents) - 1)
z, a, z_true_next = latents[i], actions[i], latents[i+1]

z_t = torch.tensor(z, dtype=torch.float32).unsqueeze(0).to(DEVICE)
a_onehot = torch.nn.functional.one_hot(torch.tensor([a], device=DEVICE), num_classes=num_actions).float()

with torch.no_grad():
    z_pred = wm(z_t, a_onehot).cpu().numpy().squeeze()

err = np.linalg.norm(z_pred - z_true_next)
print(f"Prediction error: {err:.4f} (latent L2 distance)")
