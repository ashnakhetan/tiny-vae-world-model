# visualize_world_model_latents.py
import numpy as np
import torch
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from train_world_model import WorldModel, LATENT_DIM, DEVICE
from extract_latents import encode_dataset  # if you have this

# Load data
latents = np.load("data/latents.npy")
actions = np.load("data/dataset_final_actions.npy")

# Load model
model = WorldModel(LATENT_DIM, num_actions=3, hidden_dim=64).to(DEVICE)
model.load_state_dict(torch.load("world_model.pth", map_location=DEVICE))
model.eval()

# Pick a continuous chunk
start = 100
end = start + 50

z = torch.tensor(latents[start:end], dtype=torch.float32).to(DEVICE)
a = torch.tensor(actions[start:end-1], dtype=torch.int64).to(DEVICE)
a_onehot = torch.nn.functional.one_hot(a, num_classes=3).float()

with torch.no_grad():
    z_pred = model(z[:-1], a_onehot).cpu().numpy()

z_true = latents[start+1:end]  # actual next latents

# Reduce dimension for plotting
pca = PCA(n_components=2)
pts = pca.fit_transform(np.vstack([z_pred, z_true]))
pred_2d, true_2d = pts[:len(z_pred)], pts[len(z_pred):]

plt.figure(figsize=(5,5))
plt.scatter(true_2d[:,0], true_2d[:,1], c='green', label="True z_{t+1}")
plt.scatter(pred_2d[:,0], pred_2d[:,1], c='red', alpha=0.6, label="Predicted")
plt.legend()
plt.title("World Model Latent Predictions vs Ground Truth")
plt.show()
