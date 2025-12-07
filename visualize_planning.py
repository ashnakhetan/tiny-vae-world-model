import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import gymnasium as gym
from minigrid.wrappers import FullyObsWrapper
import cv2

from train_vae import VAE, LATENT_DIM
from train_world_model import WorldModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ENV_NAME = "MiniGrid-Empty-8x8-v0"
FRAME_SIZE = 64
PLANNING_HORIZON = 5
MAX_STEPS = 30

# Restrict actions to the 3 used during WM training
ALLOWED_ACTIONS = [0, 1, 2]   # left, right, forward
NUM_ACTIONS = len(ALLOWED_ACTIONS)

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def make_env():
    return FullyObsWrapper(gym.make(ENV_NAME, render_mode="rgb_array"))

# def preprocess_frame(frame):
#     frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
#     frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
#     frame = frame.astype(np.float32) / 255.0
#     return frame  # (64,64)
def preprocess_frame(frame):
    frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))

    # If it's RGB, convert to grayscale
    if frame.ndim == 3 and frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    # If already grayscale, do nothing
    frame = frame.astype(np.float32) / 255.0
    return frame


def encode_frame(frame, vae, mean, std):
    """ Preprocess → encode → normalize latent. """
    frame = preprocess_frame(frame)
    x = torch.tensor(frame, dtype=torch.float32, device=DEVICE)
    x = x.unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        mu, logvar = vae.encode(x)

    z = mu.squeeze(0)
    z_norm = (z - mean) / std
    return z_norm.unsqueeze(0)

def decode_latent(z_norm, vae, mean, std):
    """ Denormalize latent → decode → return np array. """
    z = z_norm.squeeze(0) * std + mean
    with torch.no_grad():
        x_recon = vae.decode(z.unsqueeze(0))
    x_recon = x_recon.squeeze().cpu().numpy()
    return x_recon

def choose_goal_latent(vae, mean, std):
    """
    Pick a goal frame from dataset (best for stability).
    You MUST have a dataset_final_frames.npy somewhere.
    """
    frames = np.load("data/dataset_final_frames.npy")
    goal_frame = frames[-1]  # use last frame from a trajectory

    # Handle grayscale (shape could be (64,64) or (64,64,3))
    if goal_frame.ndim == 3:
        goal_frame = cv2.cvtColor(goal_frame, cv2.COLOR_RGB2GRAY)

    return encode_frame(goal_frame, vae, mean, std), goal_frame


# ---------------------------------------------------------
# Visualization function
# ---------------------------------------------------------

def plot_step(curr_frame, pred_frame, true_next_frame, action_scores):
    fig, ax = plt.subplots(2, 2, figsize=(8, 8))

    ax[0,0].set_title("Current Frame")
    ax[0,0].imshow(curr_frame, cmap="gray")
    ax[0,0].axis("off")

    ax[0,1].set_title("Predicted Next Frame")
    ax[0,1].imshow(pred_frame, cmap="gray")
    ax[0,1].axis("off")

    ax[1,0].set_title("Actual Next Frame")
    ax[1,0].imshow(true_next_frame, cmap="gray")
    ax[1,0].axis("off")

    ax[1,1].set_title("Action Scores")
    ax[1,1].bar(ALLOWED_ACTIONS, action_scores)
    ax[1,1].set_xlabel("Action")
    ax[1,1].set_ylabel("Score")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# Main visualization loop
# ---------------------------------------------------------

def main():
    # Load latents normalization
    z_mean = torch.tensor(np.load("data/latent_mean.npy"), dtype=torch.float32, device=DEVICE)
    z_std  = torch.tensor(np.load("data/latent_std.npy"), dtype=torch.float32, device=DEVICE)

    # Load VAE
    vae = VAE(LATENT_DIM).to(DEVICE)
    vae.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
    vae.eval()

    # Load WM
    wm = WorldModel(LATENT_DIM, NUM_ACTIONS, hidden_dim=64).to(DEVICE)
    wm.load_state_dict(torch.load("world_model.pth", map_location=DEVICE))
    wm.eval()

    # Load environment
    env = make_env()
    obs, _ = env.reset()

    # Pick a stable goal latent from dataset
    z_goal, goal_frame = choose_goal_latent(vae, z_mean, z_std)
    print("Goal latent loaded.")

    steps = 0
    done = False

    while not done and steps < MAX_STEPS:
        curr_rgb = env.render()
        curr_gray = preprocess_frame(curr_rgb)
        z = encode_frame(curr_rgb, vae, z_mean, z_std)

        # Score actions
        action_scores = []
        predicted_latents = []

        for a in ALLOWED_ACTIONS:
            a_tensor = torch.tensor([ALLOWED_ACTIONS.index(a)], device=DEVICE)
            a_onehot = F.one_hot(a_tensor, num_classes=NUM_ACTIONS).float()

            z_roll = z.clone()

            # rollout
            for _ in range(PLANNING_HORIZON):
                z_roll = wm(z_roll, a_onehot)

            predicted_latents.append(z_roll)
            score = -torch.sum((z_roll - z_goal)**2).item()
            action_scores.append(score)

        # select best action
        best_index = int(np.argmax(action_scores))
        best_action = ALLOWED_ACTIONS[best_index]
        z_pred = predicted_latents[best_index]

        # decode predicted frame
        pred_frame = decode_latent(z_pred, vae, z_mean, z_std)

        # take real env step
        obs, reward, terminated, truncated, _ = env.step(best_action)
        done = terminated or truncated
        next_gray = preprocess_frame(env.render())

        # visualize step
        plot_step(curr_gray, pred_frame, next_gray, action_scores)

        steps += 1

    print("Visualization complete.")
    env.close()


if __name__ == "__main__":
    main()
