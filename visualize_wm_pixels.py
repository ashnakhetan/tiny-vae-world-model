# visualize_pixel_predictions.py
import numpy as np
import torch
import matplotlib.pyplot as plt
from train_vae import VAE, LATENT_DIM, DEVICE
from train_world_model import WorldModel

# Load data
frames = np.load("data/dataset_final_frames.npy")
latents = np.load("data/latents.npy")
actions = np.load("data/dataset_final_actions.npy")

# Load models
vae = VAE(LATENT_DIM).to(DEVICE)
vae.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
vae.eval()

wm = WorldModel(LATENT_DIM, num_actions=3, hidden_dim=64).to(DEVICE)
wm.load_state_dict(torch.load("world_model.pth", map_location=DEVICE))
wm.eval()

idx = 500   # choose any timestep

z_t = torch.tensor(latents[idx], dtype=torch.float32).to(DEVICE)
a_t = torch.tensor(actions[idx], dtype=torch.int64).to(DEVICE)
a_onehot = torch.nn.functional.one_hot(a_t, num_classes=3).float().to(DEVICE)

with torch.no_grad():
    z_pred = wm(z_t.unsqueeze(0), a_onehot.unsqueeze(0))
    recon_pred = vae.decode(z_pred).cpu().numpy()[0].transpose(1,2,0)

true_next = frames[idx+1]

plt.figure(figsize=(6,3))
plt.subplot(1,2,1); plt.title("True Next Frame"); plt.imshow(true_next); plt.axis("off")
plt.subplot(1,2,2); plt.title("Predicted Next Frame"); plt.imshow(recon_pred); plt.axis("off")
plt.show()
