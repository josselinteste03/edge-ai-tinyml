"""Print one test frame as a C-style float array (comma separated).

Used to paste a known input into the STM32 firmware and check that the
on-device prediction matches the expected class.
"""
import argparse

import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", default="data/test/frames_test.npy")
    parser.add_argument("--labels", default="data/test/y_frames_test.npy")
    parser.add_argument("--index", type=int, default=13)
    args = parser.parse_args()

    frames = np.load(args.frames)
    labels = np.load(args.labels)

    frame = frames[args.index].astype(np.float32)
    print(f"Frame shape: {frame.shape}, dtype: {frame.dtype}, bytes: {frame.nbytes}")

    print("\n===== FRAME (flattened, float32) =====\n")
    print(", ".join(f"{x:.8f}" for x in frame.flatten()))

    print("\n===== EXPECTED CLASS (one-hot) =====")
    print(labels[args.index])
    print("class index:", int(np.argmax(labels[args.index])))
