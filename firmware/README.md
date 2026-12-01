# Firmware (Nicla Vision, OpenMV)

| File | Copy to board as | What |
|---|---|---|
| `main.py` | `main.py` | Tracker + serial streamer ([protocol](../docs/protocol.md)) |
| `ei-model.tflite` | `ei-model.tflite` | FOMO model (Edge Impulse → Deployment → **OpenMV library**) |
| `ei-model.txt` | `ei-model.txt` | Labels, one per line (`background` first) |

## Deploy

1. Flash stock **OpenMV firmware 5.x** from OpenMV IDE (Tools → Install the latest
   release firmware). No Edge Impulse firmware build is needed any more: the model
   is a file on the board's drive.
2. Copy the three files above onto the board's USB drive, then eject it.
3. Reset the board. `main.py` starts streaming `E` lines over USB serial; run
   `gaze monitor` on the host to check.

Running `main.py` from OpenMV IDE instead shows the camera view with the overlay:
a cross on the tracked eye, a circle with a miss counter while holding through a
blink, and state + FPS in the corner.

## Settings that matter

All in the CONFIG block at the top of `main.py`:

- **`WINDOW`**: square capture window. Must be square (OpenMV 5 stretches
  non-square frames to the model input) and must match the window the training
  images were captured with. A tighter window around the eye means finer gaze.
- **`VFLIP` / `HMIRROR`**: set so that looking left moves the cross left in the IDE.
- **`MODE`**: `stream` (host apps), `discrete` (standalone `D` lines), or `both`.

## Measured on the Nicla Vision (2026-11-25, OpenMV 4.5.9, iris model)

| | |
|---|---|
| FOMO inference (96×96 grayscale) | 66 ms |
| Stream rate, 240×240 window | 15.2 Hz (4.5.9); ~17.4 Hz on OpenMV 5.0.1 |
| Stream rate, 224×224 window | 17.65 Hz (OpenMV 5.0.1, 2026-12-01, 368 frames over 20.8 s) |
| Stream rate, full 320×240 frame | 6.8 Hz (why the window is the default) |
| Model / tensor arena | 56 KB / 237 KB (of a ~368 KB heap) |

The script also runs on OpenMV 4.5.x (a small shim picks the `sensor` API when `csi`
is missing).
