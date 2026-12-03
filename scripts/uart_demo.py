"""Hardware-in-the-loop demo: PC <-> STM32 over UART.

Protocol (115200 baud by default):
    1. The STM32 sends the byte 'S' when its button is pressed.
    2. The PC picks a random test frame (128 x 87 x 1, float32 -> 44,544 bytes)
       and sends it as raw bytes.
    3. The STM32 runs the embedded model and answers with ONE byte: the
       predicted class index.
    4. The PC compares it with the ground truth, plays the matching .wav file
       and accumulates an energy estimate (Wh) from a rough per-appliance
       power table.
    A new 'S' received during playback interrupts the audio and starts the
    next test immediately.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import pygame
import serial

# Class order must match the model output / training label mapping
# (alphabetical, see scripts/create_labels.py).
LABELS = [
    "air_frier",
    "aspi_1",
    "brosse_a_dent",
    "hotte",
    "machine_a_laver",
    "micro_onde",
    "seche_cheveux",
    "silence",
    "tondeuse",
]

# Rough average power per appliance, in watts (estimates, used only to
# illustrate energy accounting in the demo).
POWER_WATTS = {
    "air_frier": 1500,
    "aspi_1": 800,
    "brosse_a_dent": 2,
    "hotte": 200,
    "machine_a_laver": 500,
    "micro_onde": 1200,
    "seche_cheveux": 1800,
    "silence": 0,
    "tondeuse": 1000,
}

total_energy_wh = 0.0


def read_exact(ser, nbytes, timeout_s=2.0):
    """Read exactly nbytes from the serial port, or return None on timeout."""
    deadline = time.time() + timeout_s
    buf = bytearray()
    while len(buf) < nbytes and time.time() < deadline:
        chunk = ser.read(nbytes - len(buf))
        if chunk:
            buf.extend(chunk)
        else:
            time.sleep(0.005)
    return bytes(buf) if len(buf) == nbytes else None


def play_audio_with_consumption_interruptible(filepath, power_w, ser):
    """Play a wav file while integrating energy use (Wh).

    Returns True if the STM32 sent a new 'S' (button pressed) during playback,
    in which case the audio is stopped; False if playback ended normally.
    """
    global total_energy_wh

    if not os.path.exists(filepath):
        print(f"   [ERROR] File not found: {filepath}")
        return False

    print(f"   [AUDIO] Playing: {os.path.basename(filepath)} | {power_w} W")
    try:
        pygame.mixer.music.load(filepath)
        pygame.mixer.music.play()
    except pygame.error as e:
        print(f"   [AUDIO ERROR] {e}")
        return False

    start = time.time()
    last = start
    while pygame.mixer.music.get_busy():
        now = time.time()
        total_energy_wh += power_w * ((now - last) / 3600.0)
        last = now
        print(f"\r   {now - start:5.1f}s | total: {total_energy_wh:7.3f} Wh", end="")

        # Non-blocking check for a new button press
        if ser.read(1) == b"S":
            pygame.mixer.music.stop()
            print("\n   Button pressed again -> stop audio -> next test")
            return True
        time.sleep(0.05)

    print()
    return False


def load_test_data(data_dir):
    frames = np.load(os.path.join(data_dir, "frames_test.npy"))  # (N, 128, 87, 1) float32
    labels_onehot = np.load(os.path.join(data_dir, "y_frames_test.npy"))  # (N, 9)
    sample_ids = np.load(os.path.join(data_dir, "y_sound_file_id_test.npy"))  # (N,) file_id
    return frames, np.argmax(labels_onehot, axis=1), sample_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM3", help="serial port (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--data-dir", default="data/test", help="folder with the test .npy files")
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--audio-dir", required=True, help="folder with the raw .wav files")
    args = parser.parse_args()

    print("Loading test data...")
    try:
        X_test, y_true, ids_test = load_test_data(args.data_dir)
    except FileNotFoundError as e:
        raise SystemExit(f"Missing file: {e}")
    nb_samples = len(X_test)
    print(f"OK: {nb_samples} samples, X shape {X_test.shape}, dtype {X_test.dtype}")

    meta = pd.read_csv(args.metadata)
    id_to_name = dict(zip(meta["file_id"].astype(int), meta["file_name"].astype(str)))

    order = np.arange(nb_samples)
    np.random.shuffle(order)
    position = 0

    pygame.mixer.init()
    ser = None
    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.05)
        print(f"Connected to {args.port}. Waiting for 'S' from the STM32...")

        pending_s = False
        while True:
            if not pending_s:
                if ser.read(1) != b"S":
                    continue
            else:
                pending_s = False

            pygame.mixer.music.stop()
            print("\n-------------------------------------------")
            print("--- STM32 ready: new test ---")

            idx = order[position]
            position += 1
            if position >= nb_samples:
                print(">>> Reshuffling samples.")
                np.random.shuffle(order)
                position = 0

            sample = X_test[idx].astype(np.float32)
            real_label = int(y_true[idx])
            print(f"   [INFO] idx={idx} | true label={real_label} ({LABELS[real_label]}) | file_id={ids_test[idx]}")

            ser.reset_input_buffer()
            ser.write(sample.tobytes())

            resp = read_exact(ser, 1, timeout_s=3.0)
            if resp is None:
                print("   [STM32] No answer (timeout).")
                continue

            pred = int.from_bytes(resp, byteorder="little")
            pred_name = LABELS[pred] if 0 <= pred < len(LABELS) else str(pred)
            verdict = "CORRECT" if pred == real_label else "WRONG"
            print(f"   [STM32] prediction={pred} ({pred_name}) -> {verdict}")

            name = id_to_name.get(int(ids_test[idx]))
            if name is None:
                print("   [AUDIO] Cannot resolve the audio file (check file_id / metadata).")
                continue
            interrupted = play_audio_with_consumption_interruptible(
                os.path.join(args.audio_dir, name), POWER_WATTS.get(pred_name, 0), ser
            )
            print(f"Cumulated energy: {total_energy_wh:.3f} Wh")
            if interrupted:
                pending_s = True  # the 'S' was already consumed during playback

    except serial.SerialException as e:
        print(f"Serial error on {args.port}: {e}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if ser is not None and ser.is_open:
            ser.close()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
