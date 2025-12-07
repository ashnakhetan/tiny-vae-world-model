import numpy as np
import torch
import matplotlib.pyplot as plt
from train_vae import VAE, LATENT_DIM, DATA_PATH, DEVICE

# Load dataset
frames = np.load(DATA_PATH)  # (N, 64, 64, 3)

# Load trained VAE
vae = VAE(LATENT_DIM).to(DEVICE)
vae.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
vae.eval()

# Pick a few random examples
idxs = np.random.randint(0, len(frames), size=5)
samples = frames[idxs]  # (5, 64, 64, 3)

with torch.no_grad():
    # Convert to channels-first float32 tensor: (B, 3, 64, 64)
    inputs = torch.tensor(samples.transpose(0, 3, 1, 2), dtype=torch.float32).to(DEVICE)
    
    outputs, _, _ = vae(inputs)  # (B, 3, 64, 64)
    
    # Convert back to (H, W, C) numpy format
    outputs = outputs.cpu().numpy().transpose(0, 2, 3, 1)

# Plot original vs reconstructed frames
for i in range(len(samples)):
    plt.figure(figsize=(4, 2))
    
    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.imshow(samples[i])
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Reconstructed")
    plt.imshow(outputs[i])
    plt.axis("off")

    plt.show()
