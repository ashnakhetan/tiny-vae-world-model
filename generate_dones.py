# File: generate_dones.py
import numpy as np

FRAME_PATH = "data/dataset_final_frames.npy"
DONE_PATH  = "data/dataset_final_dones.npy"

# =======================
# Load frames
# =======================
print("Loading frames...")
frames = np.load(FRAME_PATH)   # shape: (N, 64, 64, 3)

N = len(frames)
dones = np.zeros(N, dtype=np.int32)

print(f"Total frames: {N}")

# =======================
# Detect resets via pixel jumps
# =======================

# Heuristic threshold:
# Adjacent within-episode frames have mean diff ~0.01–0.05
# Resets typically > 0.3 with RGB + large tile size
RESET_THRESHOLD = 0.25

reset_count = 0

# Mark the first frame as a reset (start of episode 0)
dones[0] = 1
reset_count += 1

for i in range(1, N):
    diff = np.mean(np.abs(frames[i] - frames[i-1]))

    if diff > RESET_THRESHOLD:
        dones[i] = 1
        reset_count += 1

print(f"Detected {reset_count} episode resets.")
print("Example diffs: small steps ≈0.01–0.05, resets ≈0.3+")
print("Note: Adjust RESET_THRESHOLD if needed based on your data.")

# =======================
# Save dones
# =======================

np.save(DONE_PATH, dones)
print(f"\nSaved dones → {DONE_PATH}")
print("Done!")
