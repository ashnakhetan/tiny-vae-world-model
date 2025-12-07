# # File: check_vae_quality.py
# import numpy as np
# import torch
# import cv2
# from train_vae import VAE, LATENT_DIM
# from extract_latents import preprocess  # if you moved preprocess elsewhere, adjust
# import matplotlib.pyplot as plt

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# data = np.load("data/dataset_final.npy")
# vae = VAE(LATENT_DIM).to(DEVICE)
# vae.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
# vae.eval()

# # pick random frames
# idxs = np.random.randint(0, len(data), size=5)
# frames = data[idxs]

# with torch.no_grad():
#     in_t = torch.tensor(frames[:, None, :, :], dtype=torch.float32).to(DEVICE)
#     recon, _, _ = vae(in_t)
#     recon = recon.cpu().numpy().squeeze(1)

# for i in range(5):
#     orig = frames[i]
#     rec = recon[i]
#     plt.figure(figsize=(4,2))
#     plt.subplot(1,2,1); plt.title("Original"); plt.imshow(orig, cmap="gray")
#     plt.subplot(1,2,2); plt.title("Reconstructed"); plt.imshow(rec, cmap="gray")
#     plt.show()

import numpy as np
import torch
import matplotlib.pyplot as plt
from train_vae import VAE, LATENT_DIM, DATA_PATH, DEVICE

# Load dataset
frames = np.load(DATA_PATH)

# Load VAE
vae = VAE(LATENT_DIM).to(DEVICE)
vae.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
vae.eval()

# Pick a few random examples
idxs = np.random.randint(0, len(frames), size=5)
samples = frames[idxs]  # shape (5, 64, 64)

with torch.no_grad():
    inputs = torch.tensor(samples[:, None, :, :], dtype=torch.float32).to(DEVICE)
    outputs, _, _ = vae(inputs)
    outputs = outputs.cpu().numpy().squeeze(1)  # (5, 64, 64)

# Plot results
for i in range(len(samples)):
    plt.figure(figsize=(4,2))

    plt.subplot(1,2,1)
    plt.title("Original")
    plt.imshow(samples[i], cmap="gray")
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.title("Reconstructed")
    plt.imshow(outputs[i], cmap="gray")
    plt.axis("off")

    plt.show()
