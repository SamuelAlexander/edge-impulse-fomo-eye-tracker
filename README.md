# Play a game with your eyes: FOMO eye tracking on the Arduino Nicla Vision

A 56 KB Edge Impulse FOMO model finds your iris 17.6 times a second on the Nicla Vision itself, and a few lines of Python turn where you look into arrow keys.

**Author:** Samuel Alexander  
**Hardware:** Arduino Nicla Vision on a 3D-printed glasses frame  
**Model:** Edge Impulse FOMO, 96x96 grayscale, int8, 56 KB  
**Difficulty:** Intermediate  
**Time:** About 6 hours, including printing the frame  
**Repository:** https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker  
**Edge Impulse project:** https://studio.edgeimpulse.com/public/792900/live

![The eye tracker in action: the frame on my face (top left), the Nicla's view of my eye with its direction thresholds and D-pad (bottom left), and the dungeon explorer running from a hooded warden and a slime (right)](images/hero.gif)

The clip above is staged: I followed a moving dot on screen, the same model and tracker ran on every recorded frame on a Mac (checked against the board's own output), and it plays at 2x speed. The live system runs on the board in real time.

## The story

<!-- SAM: check this opening is how you'd tell it -->
My first plan was a gaze mouse. I calibrated it, looked at a target, and watched the cursor jitter around it instead of landing on it. So I measured: looking from one edge of my screen to the other moved my iris about 60 px left to right and only 22 px top to bottom in the camera's view. That's far too little for a cursor. It's plenty to tell five directions apart, though: center, left, right, up and down. So the mouse became a D-pad, and the D-pad needed a game.

That's this project. Most eye trackers are infrared cameras with dedicated software, built for precision. This one asks a different question: how much hands-free control can you get from a microcontroller camera board clipped under one eye, ordinary room light, and a model small enough to fit in the board's RAM? Enough to play a game, it turns out, and the eye images never leave the board.

What you'll learn:

- Training an Edge Impulse FOMO model to find one small object (your iris) and deploying it to OpenMV
- Running it on the Nicla Vision and sending only the result over USB
- Turning a noisy position into reliable controls with a per-user calibration
- Designing game input for eyes instead of thumbs

## See it in action

<!-- SAM: these two are staged stand-ins made from the recorded take (video/final/demo/); replace with real-time phone footage and drop this comment -->
![Playing the dungeon with the eyes: the explorer runs along a corridor while the warden swoops and the slime lunges](images/demo-dungeon.gif)

![Gaze Breakout: looking right slides the paddle right to catch the ball, looking left brings it back](images/demo-breakout.gif)

## Why this stack

**The Nicla Vision** puts a 2 MP camera and a dual-core STM32H747 microcontroller on a board about 23 mm square. That's small and light enough to hang off a glasses frame, with the camera pointing up at the eye from below, and it runs the whole pipeline without a computer doing the vision.

**OpenMV** runs MicroPython on the board, and its IDE shows the camera's frame buffer live. That matters more than it sounds: aiming a camera at your own eye is much easier when you can see what it sees. Edge Impulse exports models straight to it as a file, so a new model is a file copy, not a firmware rebuild.

**On the edge** means the camera's images stay on the board. A camera pointed at your eye all day is personal data, and here the only thing that crosses the USB cable is a short line of text per frame: a 224x224 grayscale frame is 50 KB, the line is about 25 bytes. No network, no cloud, no latency from either.

**FOMO** (Faster Objects, More Objects) predicts where objects are on a coarse grid instead of drawing boxes. That's exactly the question here, "where is the iris?", and its MobileNetV2 0.35 backbone fits in the Nicla's memory with room to spare.

## How this works

![The whole project at a glance: train once in Edge Impulse Studio, see on the Nicla Vision, act on your computer](images/big-picture.png)

Every frame, the Nicla crops a 224x224 window around the eye, shrinks it to the 96x96 grayscale image the model expects, and runs FOMO. FOMO scores a 12x12 grid of cells for "iris here". The firmware turns that grid into a sub-cell position (a probability-weighted centroid around the best cell), smooths it with a tracker that holds through blinks, and prints one line per frame over USB:

```
E,432110,95,101,0.89,T
```

That's the board's clock in milliseconds, the iris position in the 224 px window, the model's confidence, and the tracker state (`T` tracking, `B` holding through a blink, `L` lost). The full format is in [`docs/protocol.md`](docs/protocol.md).

```mermaid
flowchart TB
    A[Nicla camera<br/>224x224 window] --> B[96x96 grayscale]
    B --> C[FOMO, 56 KB<br/>12x12 grid]
    C --> D[sub-cell centroid<br/>+ blink-proof tracker]
    D -->|USB serial, one line per frame| E[host: your calibrated zones]
    E --> F[arrow keys]
    F --> G[any game]
```

The host never tries to work out where on the screen you're looking. It sorts the position into five zones, using thresholds measured on your eye, and presses arrow keys. Anything that takes arrow keys becomes eye-controlled.

## What you need

- Arduino Nicla Vision and a USB cable
- A 3D printer, for the frame in [`hardware/`](hardware/)
- [OpenMV IDE](https://openmv.io/pages/download)
- A computer with Python 3.10 or newer (tested on macOS)
- A free [Edge Impulse](https://studio.edgeimpulse.com) account, if you want to retrain the model

## Step 1: print and mount the frame

The frame is six parts: `head-frame.stl`, the two ear pieces, `nose-piece.stl` with `nose-piece-mount.stl`, and `nicla-mount.stl`, which holds the board about 5 cm in front of and 3 cm below the right eye, angled up.

![The glasses frame in CAD: the head frame with nose pads, and the arm that holds the Nicla Vision below the eye](images/rig-cad.png)

From that angle the iris is a large dark disc against the white of the eye, which is what the model learned to find, and the board stays out of your line of sight.

![The frame worn: the Nicla Vision sits just below my right eye, its USB cable running down](images/rig-worn.jpg)

## Step 2: get the model from Edge Impulse

Two ways to do this. The quick one uses my model; the full one trains on your own eye.

**Option A: use my model.** It's already in this repo: [`firmware/ei-model.tflite`](firmware/) and `ei-model.txt` are exactly what the project's OpenMV deployment produces, so you can skip to Step 3. To rebuild it yourself, open the [public project](https://studio.edgeimpulse.com/public/792900/live), clone it, go to **Deployment**, pick **OpenMV library**, and **Build**. The zip holds `ei-model.tflite` and `ei-model.txt` (and an example script you won't need).

**Option B: train on your own eye.** Worth doing if my model struggles with your eye, your lighting or your frame position. It's the standard Edge Impulse object detection pipeline:

1. **Collect.** Wear the frame, open OpenMV IDE, and run the capture script in [`docs/data-collection.md`](docs/data-collection.md). It uses the same 224 px window as the tracker, which matters (see the gotcha below). Save frames with Tools, Dataset Editor while you look around: center, every edge, blinks, a few lighting changes. My dataset is 153 images, split 82/18 between training and testing.
2. **Label.** Upload the images and draw one box around the iris in each, label `iris`.

   ![Edge Impulse data acquisition: eye images from the frame, each with a box around the iris labeled iris](images/ei-studio-dataset.png)

3. **Design the impulse.** Image data at 96x96, an **Image** processing block set to **Grayscale**, and an **Object Detection** learning block.

   ![The impulse: 96x96 image input, an Image processing block, and an Object Detection learning block with one output, iris](images/ei-studio-impulse.png)

4. **Train.** Pick **FOMO (Faster Objects, More Objects) MobileNetV2 0.35**. I used 60 training cycles at a learning rate of 0.001, without data augmentation. The quantized (int8) model scored an F1 of 95.8% on the validation set.

   ![FOMO training results: F1 score 95.8% for the int8 model, with the confusion matrix and on-device estimates for the Nicla Vision](images/ei-studio-training.png)

5. **Deploy.** Deployment, **OpenMV library**, **Build**, then copy `ei-model.tflite` and `ei-model.txt` from the zip over the ones in `firmware/`.

   ![The Deployment page with OpenMV library selected as the target](images/ei-studio-deploy.png)

**Gotcha: collect at the tracker's framing.** On the Nicla's camera, VGA is a tighter crop of the sensor than QVGA, not just a sharper one. I learned this the hard way: frames captured through a 448 px VGA window showed the iris about twice as large as the model expected, and it found nothing. Capture at QVGA with the same 224 px window as `main.py`, and keep the window square (OpenMV 5 stretches non-square frames to the model's square input).

## Step 3: run the tracker on the Nicla

1. In OpenMV IDE, install the latest OpenMV firmware on the board (Tools, Install the latest release firmware).
2. Copy `ei-model.tflite`, `ei-model.txt` and `main.py` from [`firmware/`](firmware/) onto the board's USB drive, then eject it.
3. Open `main.py` in OpenMV IDE and run it while wearing the frame.

![OpenMV IDE running main.py: the frame buffer shows the eye with the tracker's cross at 92% confidence and 17.5 fps, and the serial terminal prints one E line per frame](images/openmv-ide.png)

Look left: the cross should move left. If it moves the wrong way, flip `HMIRROR` (or `VFLIP`) at the top of `main.py`; the camera faces you, so its raw view is a mirror image. The window is also there for speed: capturing the full 320x240 frame dropped the rate from 15.2 to 6.8 frames per second in my tests.

When it tracks well, disconnect OpenMV IDE and reset the board. `main.py` starts streaming on its own.

## Step 4: install the host tools

```bash
cd host
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m gaze monitor
```

`monitor` prints the live stream. `E` lines with state `T` while you look around mean everything up to here works.

## Step 5: calibrate to your eye

```bash
python -m gaze calibrate-directions
```

A dot appears at the center, then left, right, up and down; hold your gaze on each until it moves on. The result lands in `directions.json`.

Calibration matters because eyes don't move symmetrically in this camera's view. On my recorded take, the iris moved 49 px left of center but only 23 px right, 18 px up and 33 px down. A direction turns on once your iris is 57% of the way from your center to that edge, and off again below 33%, so the key doesn't flicker on the boundary.

## Step 6: play with your eyes

In one terminal:

```bash
python -m gaze keys
```

In a second terminal, start the dungeon and click its window so it has keyboard focus:

```bash
python -m gaze dungeon
```

On macOS, `gaze keys` needs Accessibility permission for your terminal (System Settings, Privacy & Security) before it can press keys.

Collect the four gems and the gate opens. A slime hunts you through the corridors, and a hooded warden sleeps in the wall until you take the gem it guards. Both really attack, and you have three hearts. The game is built around how eyes behave as a controller:

- **Turns are buffered.** Glance at the next direction a little early and the explorer keeps running and turns at the corner.
- **Short dropouts are ignored.** A one- or two-frame gap while your eye jumps between targets doesn't stop you.
- **Blips are debounced.** A new direction has to hold for 3 frames before it counts, 5 to turn back, so a stray frame can't send you into a monster.
- **The level never asks you to look down.** Down is the weakest direction from this angle, because the lower lid covers the iris.

It runs at 15 steps a second, about the camera's pace. Prefer bricks? `python -m gaze game` starts a Breakout that plays with left and right only.

## Results

| What | Measured |
|---|---|
| Model | 56 KB int8, 96x96 grayscale, labels `background` and `iris` |
| F1 score, int8 (Edge Impulse validation set) | 95.8% |
| Live stream rate on the Nicla | 17.6 Hz (OpenMV 5.0.1, 224 px window, 368 frames over 20.8 s) |
| FOMO inference on the Nicla | 66 ms (OpenMV 4.5.9) |
| Tensor arena | 237 KB of a ~368 KB heap (OpenMV 4.5.9) |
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
├── hardware/               the frame's six STL parts
├── docs/
│   ├── protocol.md         the serial line format
│   └── data-collection.md  capturing a dataset with the frame
└── images/                 figures used in this guide
```

## Troubleshooting

**`gaze` can't open the serial port.** OpenMV IDE still holds it. Disconnect the board in the IDE (or close the IDE) and try again.

**The cross moves right when you look left.** The camera's raw view is mirrored. Flip `HMIRROR` in `main.py`.

**The game doesn't move.** On macOS, give your terminal Accessibility permission, then click the game window so it has keyboard focus.

**The iris isn't found, or the cross jumps around.** Check the IDE view: the eye should sit near the middle of the window, evenly lit. If it still struggles, your eye or your frame's position differs from my training data; retrain on your own images (Step 2, Option B).

## Going further

- **Attention heatmaps.** `gaze log` records the gaze stream, and `gaze heatmap-screen` paints it over a screen recording, region by region rather than word by word. The [host README](host/README.md) has the commands, including a version for a head-mounted camera.
- **A gaze mouse** exists (`gaze mouse`), but with about 60 by 22 px of iris travel across a screen it's too jittery for fine pointing.
- **Swap the game for anything else that takes arrow keys,** from a slide deck to a robot.
