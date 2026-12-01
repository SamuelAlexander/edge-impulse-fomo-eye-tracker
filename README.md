# Play a game with your eyes: FOMO eye tracking on the Arduino Nicla Vision

A 56 KB Edge Impulse FOMO model finds your iris about 17 times a second on the Nicla Vision itself, and a few lines of Python turn where you look into arrow keys. <!-- SAM: re-measure the live rate with the current 224 px window before publishing; 17.4 Hz was measured with the earlier 240 px window on OpenMV 5.0.1 -->

**Author:** Samuel Alexander  
**Hardware:** Arduino Nicla Vision on a 3D-printed glasses frame  
**Model:** Edge Impulse FOMO, 96x96 grayscale, int8, 56 KB  
**Difficulty:** Intermediate  
**Time:** <!-- SAM: time estimate -->  
**Repository:** https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker  
**Edge Impulse project:** <!-- SAM: public project URL -->

Hands-free control usually means an infrared eye tracker and dedicated software. This project goes the other way: a microcontroller camera board clipped under one eye, a model small enough to fit in its RAM, and ordinary visible light. It's not precise enough to replace a mouse, and it doesn't try to. What it does well is tell left from right from up, reliably and fast enough to play a game.

![The dungeon game played with the eyes: the eye band and the Nicla's view on the left, the explorer escaping a slime and a hooded warden on the right](images/hero.gif)

The clip above is staged: I followed a moving dot on screen, the same model and tracker ran on every recorded frame on a Mac (checked against the board's own output), and it plays at 2x speed. The live version below runs on the board in real time.

## See it in action

<!-- SAM: real-time clip, see SHOTLIST.md item 4 -->
![Playing the dungeon live with gaze control, real speed](images/live-demo.gif)

What the Nicla sees while it tracks, in OpenMV IDE: the tracked iris, the decided direction, and the frame rate in the corner.

![OpenMV IDE frame buffer with the tracker overlay on the eye](images/openmv-ide.png)

## How this works

The camera sits about 5 cm in front of and 3 cm below the right eye, looking up at it. Every frame, the Nicla crops a 224x224 window around the eye, shrinks it to the 96x96 grayscale image the model expects, and runs FOMO. FOMO doesn't draw boxes; it scores a 12x12 grid of cells for "iris here". The firmware turns that grid into a sub-cell position (a probability-weighted centroid around the best cell), smooths it with a tracker that holds through blinks, and streams one line per frame over USB:

```
E,<ms>,<x>,<y>,<conf>,<state>
```

That's a timestamp, the iris position in the 224 px window, the model's confidence, and the tracker state (`T` tracking, `B` holding through a blink, `L` lost). The full format is in [`docs/protocol.md`](docs/protocol.md).

The host never tries to work out where on the screen you're looking. With this camera angle, my iris travels only about 60 px left to right and 22 px top to bottom across a whole screen, which is too coarse for a cursor but plenty for five zones: center, left, right, up and down. A short calibration measures where your iris sits for each, and the thresholds sit partway between.

```mermaid
flowchart LR
    A[Nicla camera<br/>224x224 window] --> B[96x96 grayscale]
    B --> C[FOMO, 56 KB<br/>12x12 grid]
    C --> D[sub-cell centroid<br/>+ blink-proof tracker]
    D -->|USB serial, one line per frame| E[host: your calibrated<br/>thresholds]
    E --> F[arrow keys]
    F --> G[any game]
```

Because the output is plain arrow keys, anything that takes arrow keys becomes eye-controlled. The repo ships two games built for it, including the dungeon from the clip above.

## What you need

- Arduino Nicla Vision and a USB cable
- The 3D-printed glasses frame (print files in [`hardware/`](hardware/)) <!-- SAM: add STL/STEP -->
- [OpenMV IDE](https://openmv.io/pages/download)
- A computer with Python 3.10 or newer (tested on macOS)

## Step 1: mount the camera

Print the frame from [`hardware/`](hardware/) and mount the Nicla so the lens points up at your right eye from just below it. The board sits out of your line of sight, and from this angle the iris is a large dark disc against the white of the eye, which is what the model learned to find.

<!-- SAM: rig photos, see SHOTLIST.md items 2 and 3 -->
![The glasses frame worn, with the Nicla Vision below the right eye](images/rig-worn.jpg)

## Step 2: run the tracker on the Nicla

1. In OpenMV IDE, install the latest OpenMV firmware on the board (Tools, Install the latest release firmware). The model ships as a file, so no Edge Impulse firmware build is needed.
2. Copy `ei-model.tflite`, `ei-model.txt` and `main.py` from [`firmware/`](firmware/) onto the board's USB drive, then eject it.
3. Open `main.py` in OpenMV IDE and run it while wearing the frame. Look left: the cross on your eye should move left.

If it moves the wrong way, flip `HMIRROR` (or `VFLIP`) at the top of `main.py`. The camera faces you, so its raw view is a mirror image.

Two settings in `main.py` matter more than they look. The capture `WINDOW` must be square, because OpenMV 5 stretches non-square frames to the model's square input. And it's a window rather than the full frame on purpose: capturing the whole 320x240 frame dropped the rate from 15.2 to 6.8 frames per second in my tests.

When it tracks well, disconnect OpenMV IDE and reset the board. `main.py` starts streaming on its own.

## Step 3: install the host tools

```bash
cd host
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m gaze monitor
```

`monitor` prints the live stream. Seeing `E` lines with state `T` while you look around means everything up to this point works.

## Step 4: calibrate to your eye

```bash
python -m gaze calibrate-directions
```

A dot appears at the center, then left, right, up and down; hold your gaze on each until it moves on. The result lands in `directions.json`.

Calibration matters more than it seems, because eyes don't move symmetrically in this camera's view. On my take, the iris moved 49 px left of center but only 23 px right, 18 px up and 33 px down. A direction turns on once your iris is 57% of the way from your center to that edge and off again below 33%, so the key doesn't flicker on the boundary.

## Step 5: play with your eyes

In one terminal:

```bash
python -m gaze keys
```

In a second terminal, start the dungeon and click its window so it has keyboard focus:

```bash
python -m gaze dungeon
```

On macOS, `gaze keys` needs Accessibility permission for your terminal (System Settings, Privacy & Security) before it can press keys.

Collect the four gems, and the gate opens. A slime hunts you through the corridors, and a hooded warden sleeps in the wall until you take the gem it guards. Both really attack, and you have three hearts.

The game is built around how eyes behave as a controller:

- **Turns are buffered.** Glance at the next direction a little early and the explorer keeps running and turns at the corner.
- **Short dropouts are ignored.** A one- or two-frame gap while your eye jumps between targets doesn't stop you.
- **Blips are debounced.** A new direction has to hold for 3 frames before it counts, 5 to turn back, so a stray frame can't send you into a monster.
- **The level never asks you to look down.** Down is the weakest direction from this angle, because the lower lid covers the iris.

It runs at 15 steps a second, about the camera's pace. Prefer bricks? `python -m gaze game` starts a Breakout that plays with left and right only.

## Results

| What | Measured |
|---|---|
| Model | 56 KB int8, 96x96 grayscale, labels `background` and `iris` |
| FOMO inference on the Nicla | 66 ms (OpenMV 4.5.9) |
| Tensor arena | 237 KB of a ~368 KB heap (OpenMV 4.5.9) |
| Live stream rate | 17.4 Hz (OpenMV 5.0.1, 240 px window) <!-- SAM: re-measure at 224 --> |
| Model F1 (Edge Impulse test set) | <!-- SAM: from the training screenshot --> |
| Directions read correctly, recorded 59 s take | 98.9% |

The last number comes from the take behind the hero clip: the share of frames, while a direction was held, in which the tracker reported the right one (each move's first 0.6 s of reaction time excluded).

## Project structure

```
.
├── firmware/
│   ├── main.py             tracker + serial streamer for OpenMV
│   ├── ei-model.tflite     the FOMO model (Edge Impulse, OpenMV library deployment)
│   └── ei-model.txt        labels
├── host/
│   ├── gaze/               calibration, keys, mouse, logging, heatmaps (the `gaze` command)
│   └── game/
│       ├── dungeon/        the dungeon game (`gaze dungeon`)
│       └── breakout.py     Breakout (`gaze game`)
├── docs/
│   ├── protocol.md         the serial line format
│   └── data-collection.md  capturing a dataset with the rig
├── hardware/               print files for the glasses frame
└── images/                 figures used in this guide
```

## Troubleshooting

Everything here actually happened during this build.

**`gaze` can't open the serial port.** OpenMV IDE still holds it. Disconnect the board in the IDE (or close the IDE) and run the command again.

**The cross moves right when you look left.** The camera faces you, so its raw view is mirrored. Flip `HMIRROR` in `main.py`.

**Detection drops when you look down.** The lower lid covers the iris from below. Calibration measures what range you actually have, and the dungeon's level avoids down moves for this reason.

**`gaze keys` runs, but the game doesn't move.** On macOS, give your terminal Accessibility permission, then click the game window so it has keyboard focus.

**A font error when the calibration screen or a game opens.** Plain `pygame` 2.6.1 installs on Python 3.14 without a working font module. The host requires `pygame-ce` instead, a drop-in replacement; make sure plain `pygame` isn't installed in the same environment.

**Your own training images look zoomed in.** On the Nicla's camera, VGA is a tighter crop of the sensor than QVGA, not just a sharper one. Capture at a 448 px VGA window and the iris comes out about twice the size the model learned on, and it finds nothing. Capture training data at QVGA with the same 224 px window as `main.py`.

## Going further

- **Attention heatmaps.** `gaze log` records the gaze stream, and `gaze heatmap-screen` paints it over a screen recording, region by region rather than word by word. The [host README](host/README.md) has the commands, including a version for a head-mounted camera.
- **Train your own model.** Record your own eye with the rig at the same window as `main.py`, label the iris, and train FOMO on 96x96 grayscale in Edge Impulse Studio. [`docs/data-collection.md`](docs/data-collection.md) has the capture script and a collection plan; the public project above is a starting point you can clone.
- **A gaze mouse** exists (`gaze mouse`), but with about 60 by 22 px of iris travel across a screen it's too jittery for fine pointing.
- **Swap the game for anything else that takes arrow keys,** from a slide deck to a robot.
