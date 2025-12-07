import gymnasium as gym
from minigrid.wrappers import FullyObsWrapper
import numpy as np
import cv2, os

# ---------------- CONFIG ----------------
ENV_NAME = "MiniGrid-Empty-8x8-v0" # no obstacles
NUM_EPISODES = 1000 # increase this later
MAX_STEPS = 100 # to flag infinite loops
FRAME_SIZE = 64
BATCH_SIZE = 500 # number of frames per checkpoint  
FRAMES_DIR = "data/frames"
ACTIONS_DIR = "data/actions"
FINAL_FRAMES_PATH = "data/dataset_final_frames.npy"
FINAL_ACTIONS_PATH = "data/dataset_final_actions.npy"
# ----------------------------------------

def preprocess(frame):
    """ Preprocess raw RGB frame into 64x64 grayscale float32 array. """
    frame = cv2.resize(frame, (FRAME_SIZE, FRAME_SIZE))
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return frame.astype(np.float32) / 255.0

def next_checkpoint_idx():
    files = [f for f in os.listdir(FRAMES_DIR) if f.endswith(".npy")]
    if not files:
        return 0
    return max(int(f.split('_')[1].split('.')[0]) for f in files) + BATCH_SIZE

def collect():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(ACTIONS_DIR, exist_ok=True)
    
    env = FullyObsWrapper(gym.make(ENV_NAME, render_mode="rgb_array", tile_size=32))
    buffer = []
    actions = []
    checkpoint_idx = next_checkpoint_idx()
    total_frames = checkpoint_idx
    action_counts = {a: 0 for a in range(0,7)}
    base_probs = np.array([0.25, 0.25, 0.5, 0, 0, 0, 0]) 
    after_turn_probs = np.array([0.1, 0.1, 0.8, 0, 0, 0, 0])
    prev_was_turn = False

    print(f"Resuming from frame index: {checkpoint_idx}")

    for ep in range(NUM_EPISODES):
        obs, _ = env.reset()
        for step in range(MAX_STEPS):
            action = env.action_space.sample(probability=after_turn_probs if prev_was_turn else base_probs) # turn end back on for obstacle paths
            prev_was_turn = action in [0, 1] # a turn
            action_counts[action] += 1
            obs, reward, terminated, truncated, _ = env.step(action)
            # visualize the env and save to file
            frame_rgb = env.render()
            if ep == 0 and step < 200:
                cv2.imwrite(f"frame_{total_frames:05d}.png", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            
            frame = preprocess(frame_rgb)
            buffer.append(frame)
            actions.append(action)
            total_frames += 1

            if len(buffer) >= BATCH_SIZE:
                path = os.path.join(FRAMES_DIR, f"frames_{checkpoint_idx:05d}.npy")
                np.save(path, np.stack(buffer))
                actions_path = os.path.join(ACTIONS_DIR, f"actions_{checkpoint_idx:05d}.npy")
                np.save(actions_path, np.stack(actions))

                print(f"💾 Saved {len(buffer)} frames → {path}")
                buffer = []
                actions = []
                checkpoint_idx += BATCH_SIZE

            if terminated or truncated:
                print("Episode ended")
                break
        print(f"Episode {ep+1}/{NUM_EPISODES} finished in {step+1} steps")

    # Save remaining frames
    if buffer:
        path = os.path.join(FRAMES_DIR, f"frames_{checkpoint_idx:05d}.npy")
        np.save(path, np.stack(buffer))
        path = os.path.join(ACTIONS_DIR, f"actions_{checkpoint_idx:05d}.npy")
        np.save(path, np.stack(actions))
        print(f"💾 Saved final {len(buffer)} frames → {path}")

    print(f"\n✔️ Collection complete – total frames: {total_frames}")

def combine_checkpoints(dir, final_path):
    files = sorted(
        [f for f in os.listdir(dir) if f.endswith(".npy")],
        key=lambda x: int(x.split('_')[1].split('.')[0])
    )
    arrays = [np.load(os.path.join(dir, f)) for f in files]
    combined = np.concatenate(arrays)
    np.save(final_path, combined)
    print(f"\n🚀 Final dataset saved → {final_path} with shape {combined.shape}")

if __name__ == "__main__":
    collect()
    combine_checkpoints(FRAMES_DIR, FINAL_FRAMES_PATH)
    combine_checkpoints(ACTIONS_DIR, FINAL_ACTIONS_PATH)