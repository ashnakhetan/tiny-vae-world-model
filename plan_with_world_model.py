import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
from minigrid.wrappers import FullyObsWrapper
import cv2

from train_vae import VAE, LATENT_DIM
from train_world_model import WorldModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ENV_NAME = "MiniGrid-Empty-8x8-v0"
FRAME_SIZE = 64
PLANNING_HORIZON = 20
NUM_EPISODES = 5
MAX_STEPS = 1000


# =======================================================
# Helpers
# =======================================================

def make_env():
    return FullyObsWrapper(gym.make(ENV_NAME, render_mode="rgb_array"))

def preprocess_frame(frame):
    """Return 1×64×64 grayscale normalized frame."""
    frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)       # grayscale
    frame = frame.astype(np.float32) / 255.0
    return frame  # shape = (64, 64)

def frame_to_latent(frame, vae, mean, std):
    """
    frame: (64,64) numpy.
    Returns: normalized latent z_t (1, latent_dim)
    """
    x = torch.tensor(frame, dtype=torch.float32, device=DEVICE).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        mu, logvar = vae.encode(x)   # (1, latent_dim)
    z = mu.squeeze(0)
    z = (z - mean) / std            # normalize to match world model training
    return z.unsqueeze(0)

def encode_frame(frame, vae, mean, std):
    """
    Convert a raw or preprocessed frame into a normalized latent.
    """
    frame = preprocess_frame(frame)               # to 64x64 grayscale
    x = torch.tensor(frame, dtype=torch.float32, device=DEVICE)
    x = x.unsqueeze(0).unsqueeze(0)               # -> (1,1,64,64)

    with torch.no_grad():
        mu, logvar = vae.encode(x)                # (1, latent_dim)

    z = mu.squeeze(0)
    z_norm = (z - mean) / std                     # world-model normalization

    return z_norm.unsqueeze(0)


def get_goal_latent(env, vae, mean, std):
    """
    Put agent *near* goal (not on it), render, encode latent.
    """
    env.reset()
    base = env.unwrapped

    # GOAL_POS = (6, 6)
    goal_frame = np.load("data/dataset_final_frames.npy")[100]
    z_goal = frame_to_latent(goal_frame, vae, mean, std)
    gx, gy = z_goal
    base.agent_pos = (gx, max(0, gy - 1))   # directly above the goal
    base.agent_dir = 2                      # face downward (toward goal)

    frame = env.render()
    frame_proc = preprocess_frame(frame)
    z_goal = frame_to_latent(frame_proc, vae, mean, std)
    return z_goal


# =======================================================
# Main
# =======================================================

def main():
    # Load latent normalization
    z_mean = torch.tensor(np.load("data/latent_mean.npy"), dtype=torch.float32, device=DEVICE)
    z_std  = torch.tensor(np.load("data/latent_std.npy"), dtype=torch.float32, device=DEVICE)

    # Load VAE
    vae = VAE(LATENT_DIM).to(DEVICE)
    vae.load_state_dict(torch.load("vae.pth", map_location=DEVICE))
    vae.eval()

    # Determine number of actions
    tmp_env = make_env()
    num_actions = 3            # override, because training used 3
    allowed_actions = [0, 1, 2]   # turn left, turn right, forward

    tmp_env.close()

    # Load world model
    wm = WorldModel(LATENT_DIM, num_actions, hidden_dim=64).to(DEVICE)
    wm.load_state_dict(torch.load("world_model.pth", map_location=DEVICE))
    wm.eval()

    env = make_env()

    # Precompute goal latent
    z_goal = get_goal_latent(env, vae, z_mean, z_std)

    successes = 0

    for ep in range(NUM_EPISODES):
        obs, _ = env.reset()
        done = False
        steps = 0

        while not done and steps < MAX_STEPS:
            frame = env.render()
            frame_proc = preprocess_frame(frame)
            z = frame_to_latent(frame_proc, vae, z_mean, z_std)  # (1,latent)

            # Evaluate every action
            best_a = None
            best_score = -1e9

            for a in allowed_actions:
                a_tensor = torch.tensor([allowed_actions.index(a)], device=DEVICE)
                a_onehot = F.one_hot(a_tensor, num_classes=len(allowed_actions)).float()

                z_roll = z.clone()

                # rollout H steps
                for _ in range(PLANNING_HORIZON):
                    z_roll = wm(z_roll, a_onehot)

                # negative distance to goal latent
                score = -torch.sum((z_roll - z_goal)**2).item()

                if score > best_score:
                    best_score = score
                    best_a = a

            # Execute
            obs, reward, terminated, truncated, info = env.step(best_a)
            steps += 1

            if terminated or truncated:
                done = True
                successes += int(reward > 0)

        print(f"Episode {ep+1}: success={reward>0}, steps={steps}")

    print(f"\nSuccesses: {successes}/{NUM_EPISODES}")
    env.close()


if __name__ == "__main__":
    main()
