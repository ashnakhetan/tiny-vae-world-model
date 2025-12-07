import numpy as np

frames = np.load("data/dataset_final_frames.npy")  # (N, 64, 64)
diffs = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1,2))

print("Mean change:", np.mean(diffs))
print("Frames with ~no change:", np.sum(diffs < 1e-3), "/", len(diffs))
