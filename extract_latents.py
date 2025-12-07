import torch
import numpy as np
from train_vae import VAE, LATENT_DIM, DATA_PATH, DEVICE

SAVE_PATH = "data/latents.npy"
BATCH_SIZE = 64

@torch.no_grad()
def encode_dataset():
    print("📥 Loading dataset and VAE...")
    
    data = np.load(DATA_PATH)  # (N, 64, 64)
    data = np.expand_dims(data, 1)  # (N, 1, 64, 64)
    data = torch.tensor(data, dtype=torch.float32).to(DEVICE)

    model = VAE(LATENT_DIM).to(DEVICE)
    model.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
    model.eval()

    latents = []

    print("🔁 Encoding frames into latents...")
    for i in range(0, len(data), BATCH_SIZE):
        batch = data[i:i+BATCH_SIZE]
        mu, _ = model.encode(batch)
        latents.append(mu.cpu().numpy())

    latents = np.concatenate(latents, axis=0)
    np.save(SAVE_PATH, latents)

    print(f"🎯 Finished extracting {latents.shape[0]} latents of size {LATENT_DIM}")
    print(f"💾 Saved to {SAVE_PATH} (shape: {latents.shape})")

if __name__ == "__main__":
    encode_dataset()
