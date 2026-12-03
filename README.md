# Edge AI: appliance sound classification for an STM32

End-to-end TinyML project: build a custom audio dataset, train a compact CNN,
evaluate it on recordings it has never seen, and test an embedded version on an
STM32 microcontroller through a hardware-in-the-loop UART bench.

The classifier recognises **9 classes** of household sounds (air fryer, vacuum
cleaner, electric toothbrush, range hood, washing machine, microwave, hair
dryer, silence, lawn mower). A rough per-appliance power table then turns the
predictions into a demo energy estimate.

## Results

Evaluation on **18 test recordings (2 per class) never seen during training or model selection**
(split by file: 6 train / 2 validation / 2 test per class, see `results/split.csv`):

| Metric | Value |
|---|---|
| Frame-level accuracy (523 test frames) | **93.7 %** |
| Recording-level accuracy (majority vote of frames) | 100 % (18 / 18) |
| Parameters | 12,738 (about 50 KB in float32) |

![Confusion matrix](results/confusion_matrix.png)

Weakest classes: hair dryer (76 %, mostly mistaken for the range hood) and silence (86 %). Training
curves are in `results/training_curves.png`.

### How the evaluation evolved

| Notebook | Split | Test accuracy |
|---|---|---|
| `notebooks/01_training_frame_split.ipynb` | random 80/20 **by frame** | 95.99 % (optimistic, see below) |
| `notebooks/02_training_file_split.ipynb` | **by recording**, separate validation set | 93.7 % |

The first version shuffled overlapping 2 s frames before splitting, so frames from the same recording
were in both train and test, and the test set also drove early stopping. Version 2 fixes both. Its first
run collapsed to one class because early stopping restored an untrained epoch; the final notebook ignores
the first epochs (`start_from_epoch`) and uses a faster BatchNorm momentum.

### Limitations

- Only 10 recordings per class, from a single environment; 18 test files means the recording-level
  100 % has a wide uncertainty. A cross-validation by file would be the next step.
- Each recording is min-max normalised as a whole before framing, which a streaming device cannot do.
- Embedded deployment (STM32Cube.AI) and the UART bench were done with the first model version.
  The v2 model has the same architecture and size, but it has not been re-flashed, so no
  on-device figures (flash, RAM, latency) are reported here. The CubeIDE project is not included.

## Data and preprocessing

- 90 recordings (10 per class), resampled to 22.05 kHz.
- 2 s windows with a 1 s hop, converted to a 128-band mel spectrogram (1-8 kHz, `n_fft=512`) in dB:
  one input is a `128 x 87 x 1` float32 tensor (44,544 bytes), about 29 frames per recording.
- Z-score normalisation with training-set statistics (`results/normalization.json`).
- Preprocessing runs on the PC; the STM32 receives the already-computed frame and runs only the network.

## Model

Small depthwise-separable CNN designed for a microcontroller budget
(input `128 x 87 x 1`):

| Block | Layers |
|---|---|
| 1 | SeparableConv2D(16, 3x3) - BatchNorm - MaxPool - Dropout 0.15 |
| 2 | SeparableConv2D(32, 3x3) - BatchNorm - MaxPool - Dropout 0.20 |
| 3 | SeparableConv2D(64, 3x3) - BatchNorm - MaxPool - Dropout 0.25 |
| 4 | Conv2D(64, 1x1) - BatchNorm - Dropout 0.20 |
| Head | GlobalAveragePooling - Dense(64) - Dropout 0.35 - Dense(9, softmax) |

The trained model is `model/sound_classifier_9classes_v2.keras`.

## Repository layout

```
notebooks/  training notebooks (Colab)
model/      trained Keras model (v2)
results/    metrics, confusion matrix, training curves, file split, normalisation constants
data/       metadata.csv + dataset description (audio not versioned, see data/README.md)
scripts/    create_metadata.py, create_labels.py, export_frame_for_stm32.py, uart_demo.py
```

## On-device test bench

`scripts/uart_demo.py` talks to the board:

1. the STM32 sends `S` when its button is pressed;
2. the PC sends one random test frame (128 x 87 x 1 float32 = 44,544 bytes);
3. the STM32 runs the embedded network and replies with one byte (class index);
4. the PC checks the answer against the ground truth, plays the matching
   recording and accumulates an energy estimate.

```bash
pip install -r requirements.txt
python scripts/uart_demo.py --port COM3 --audio-dir data/audio_raw
```

`scripts/export_frame_for_stm32.py` prints a single frame as a float array to
paste into the firmware for a quick on-target sanity check.

## Author

Josselin Teste, engineering degree in embedded systems (Mines Saint-Etienne).

License: MIT
