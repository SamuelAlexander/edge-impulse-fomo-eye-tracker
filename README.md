# Play a game with your eyes on the Arduino Nicla Vision

A 56 KB Edge Impulse FOMO model finds your iris 17.6 times a second on the Nicla Vision itself, and a few lines of Python turn where you look into arrow keys.

**Author:** Samuel Alexander  
**Hardware:** Arduino Nicla Vision on a 3D-printed glasses frame  
**Model:** Edge Impulse FOMO, 96x96 grayscale, int8, 56 KB  
**Difficulty:** Intermediate  
**Time:** About 6 hours, including printing the frame  
**Repository:** https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker  
**Edge Impulse project:** https://studio.edgeimpulse.com/public/792900/live

![The eye tracker in action: the frame on my face (top left), the Nicla's view of my eye with its direction thresholds and D-pad (bottom left), and the dungeon explorer running from a hooded warden and a slime (right)](images/hero.gif)

## The story

I wanted to use my computer with my eyes alone. Look at a button, and the cursor goes there. Done well, that's also an accessibility device: for someone who can't use their hands, eye control can be the main way into a computer, and the trackers made for it are dedicated infrared hardware.

So I clipped a microcontroller camera under one eye, trained a small Edge Impulse model to find the iris, and tried it as a mouse. The cursor jittered around every target instead of landing on it. Then I measured. Looking from one edge of my screen to the other moved my iris only about 60 px left to right and 22 px top to bottom in the camera's view. That's far too little for a cursor, but plenty to tell five directions apart. So the mouse became a D-pad, and the D-pad needed a game.

Arrow keys are a modest start, but anything that takes them becomes eye-controlled, from a game to a slide deck. The vision runs on a board about the size of a postage stamp, in ordinary room light, and the images of your eye never leave it.

What you'll learn:

- Training an Edge Impulse FOMO model to find one small object, and running it on the Nicla Vision under OpenMV
- Getting a position finer than FOMO's 12x12 output grid
- Why the board should send numbers, not images
- Turning a noisy, lopsided eye signal into dependable arrow keys, and designing game controls for your eyes

## See it in action

![Playing the dungeon with the eyes: the explorer runs along a corridor while the warden swoops and the slime lunges](images/demo-dungeon.gif)

![Gaze Breakout: looking right slides the paddle right to catch the ball, looking left brings it back](images/demo-breakout.gif)

## Why this stack

**Nicla Vision.** A 2 MP camera and a dual-core STM32H747 on a board about 23 mm square. It's light enough to hang off a glasses frame below the eye, and it does all the vision itself.

**OpenMV.** MicroPython on the board, with an IDE that shows the camera's frame buffer live, which makes aiming a camera at your own eye far easier. Edge Impulse exports straight to it, so a new model is a file copy, not a firmware rebuild.

**Edge AI.** A camera watching your eye is personal data, so the images stay on the board. Only a short line of text per frame crosses the USB cable: about 25 bytes, against 50 KB for a 224x224 grayscale frame.

**FOMO.** FOMO (Faster Objects, More Objects) predicts where objects are on a coarse grid instead of drawing boxes. "Where is the iris?" is exactly that question, and the MobileNetV2 0.35 version fits in the Nicla's memory with room to spare.

## How this works

![The whole project at a glance: train once in Edge Impulse Studio, see on the Nicla Vision, act on your computer](images/big-picture.png)

Every frame, the Nicla crops a 224x224 window around the eye, shrinks it to the 96x96 grayscale image the model expects, and runs FOMO. FOMO scores a 12x12 grid of cells for "iris here", so on its own it places the iris only to the nearest cell, about 19 px of the window. The firmware does better by averaging the cell positions around the best cell, weighted by their scores, which lands between cell centers. A tracker then smooths that position and holds it through blinks, and the board prints one line per frame over USB:

```
E,432110,95,101,0.89,T
```

That's the board's clock in milliseconds, the iris position in the 224 px window, the model's confidence, and the tracker state (`T` tracking, `B` holding through a blink, `L` lost). The full format is in the [protocol doc](https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker/blob/main/docs/protocol.md).

```mermaid
flowchart TB
    subgraph board["On the Nicla Vision (OpenMV)"]
        A["Nicla camera<br/>224 x 224 window"] --> B["96 x 96 grayscale"]
        B --> C["FOMO, 56 KB<br/>12 x 12 grid"]
        C --> D["Sub-cell centroid<br/>+ blink-proof tracker"]
    end
    subgraph host["On your computer (Python)"]
        E["Your calibrated zones"] --> F["Arrow keys"]
        F --> G["Any game"]
    end
    D -->|"USB serial, one line per frame"| E
```

The host never works out where on the screen you're looking. It sorts the position into five zones (center, left, right, up, down), using thresholds measured on your eye, and presses arrow keys.

## What you need

- Arduino Nicla Vision and a USB cable
- A 3D printer, for the frame (STL files in the [hardware folder](https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker/tree/main/hardware))
- [OpenMV IDE](https://openmv.io/pages/download)
- A computer with Python 3.10 or newer (tested on macOS)
- A free [Edge Impulse](https://studio.edgeimpulse.com) account, if you want to retrain the model

## Step 1: print and mount the frame

The frame is six parts: the head frame, two ear pieces, a nose piece with its mount, and `nicla-mount.stl`, which holds the board about 5 cm in front of and 3 cm below the right eye, angled up.

![The glasses frame in CAD: the head frame with nose pads, and the arm that holds the Nicla Vision below the eye](images/rig-cad.png)

From below, the iris is a large dark disc against the white of the eye, which is easy for a small model to find, and the board stays out of your line of sight.

![The frame worn: the Nicla Vision sits just below my right eye, its USB cable running down](images/rig-worn.jpg)

## Step 2: get the model from Edge Impulse

Use my model, or train one on your own eye.

**Option A: use my model.** The repo's [firmware folder](https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker/tree/main/firmware) already has `ei-model.tflite` and `ei-model.txt`, exactly as the project's OpenMV deployment produces them, so you can go straight to Step 3. To build them yourself, clone the [public project](https://studio.edgeimpulse.com/public/792900/live), open **Deployment**, pick **OpenMV library**, and **Build**. The zip holds the same two files plus an example script you won't need.

**Option B: train on your own eye.** Worth it if my model struggles with your eye, your lighting or your frame. It's the standard Edge Impulse object detection flow:

1. **Collect.** Wear the frame, open OpenMV IDE, and run the capture script from the [data collection guide](https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker/blob/main/docs/data-collection.md). It uses the same 224 px window as the tracker, which matters (see the gotcha below). Save frames with Tools, Dataset Editor while you look around: center, every edge, blinks, a few lighting changes. My dataset has 153 images, split 82/18 between training and testing.
2. **Label.** Upload the images and draw one box around the iris in each, labeled `iris`.

   ![Edge Impulse data acquisition: eye images from the frame, each with a box around the iris labeled iris](images/ei-studio-dataset.png)

3. **Design the impulse.** Image data at 96x96, an **Image** processing block set to **Grayscale**, and an **Object Detection** learning block.

   ![The impulse: 96x96 image input, an Image processing block, and an Object Detection learning block with one output, iris](images/ei-studio-impulse.png)

4. **Train.** Pick **FOMO (Faster Objects, More Objects) MobileNetV2 0.35**. I used 60 training cycles at a learning rate of 0.001, with no data augmentation. The quantized (int8) model scored an F1 of 95.8% on the validation set.

   ![FOMO training results: F1 score 95.8% for the int8 model, with the confusion matrix and on-device estimates for the Nicla Vision](images/ei-studio-training.png)

5. **Deploy.** Deployment, **OpenMV library**, **Build**, then copy `ei-model.tflite` and `ei-model.txt` from the zip over the ones in `firmware/`.

   ![The Deployment page with OpenMV library selected as the target](images/ei-studio-deploy.png)

**Gotcha: collect at the tracker's framing.** On the Nicla's camera, VGA is a tighter crop of the sensor than QVGA, not only a sharper image. Frames captured through a 448 px VGA window showed the iris about twice as large as the model expected, and it found nothing. Capture at QVGA with the same 224 px window as `main.py`, and keep the window square, because OpenMV 5 stretches non-square frames to fit the model's square input. The general rule: collect training data through the same pipeline the model will see live.

## Step 3: run the tracker on the Nicla

1. In OpenMV IDE, install the latest OpenMV firmware on the board (Tools, Install the latest release firmware).
2. Copy `main.py`, `ei-model.tflite` and `ei-model.txt` from the [firmware folder](https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker/tree/main/firmware) onto the board's USB drive, then eject it.
3. Open `main.py` in OpenMV IDE and run it while wearing the frame.

![OpenMV IDE running main.py: the frame buffer shows the eye with the tracker's cross at 92% confidence and 17.5 fps, and the serial terminal prints one E line per frame](images/openmv-ide.png)

Look left, and the cross should move left. If it moves the wrong way, flip `HMIRROR` (or `VFLIP`) at the top of `main.py`; the camera faces you, so its raw view is a mirror image. The small window also buys speed: capturing the full 320x240 frame dropped the rate from 15.2 to 6.8 frames per second in my tests.

When it tracks well, disconnect OpenMV IDE and reset the board. `main.py` starts streaming on its own.

## Step 4: install the host tools

```bash
cd host
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m gaze monitor
```

`monitor` prints the live stream. If you see `E` lines with state `T` while you look around, everything up to here works.

## Step 5: calibrate to your eye

```bash
python -m gaze calibrate-directions
```

A dot appears at the center, then left, right, up and down. Hold your gaze on each until it moves on. The result is saved to `directions.json`.

Calibration matters because eyes don't move symmetrically in this camera's view. For my eye, the iris moved 49 px left of center but only 23 px right, 18 px up and 33 px down. A direction turns on once your iris is 57% of the way from your center to that edge, and turns off again below 33%. That gap, called hysteresis, stops a key from flickering when your eye rests near a boundary.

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

Collect the four gems and the gate opens. A slime hunts you through the corridors, and a hooded warden sleeps in the wall until you take the gem it guards. Both attack, and you have three hearts. The rules are shaped around how eyes behave as a controller:

- **Turns are buffered.** Glance at the next direction a little early and the explorer keeps running, then turns at the corner.
- **Movement coasts.** If the direction drops for a frame or two while your eye jumps between targets, the explorer keeps going.
- **Directions are debounced.** A new direction must hold for 3 frames before it counts, 5 to turn back, so a passing glance doesn't change your course.

The game runs at 15 steps a second, close to the camera's rate. For something simpler, `python -m gaze game` starts a Breakout that uses only left and right.

## Results

| What | Measured |
|---|---|
| Model | 56 KB int8, 96x96 grayscale, labels `background` and `iris` |
| F1 score, int8 (Edge Impulse validation set) | 95.8% |
| Live stream rate on the Nicla | 17.6 Hz (OpenMV 5.0.1, 224 px window, 368 frames over 20.8 s) |
| FOMO inference on the Nicla | 66 ms (OpenMV 4.5.9) |
| Tensor arena | 237 KB of a ~368 KB heap (OpenMV 4.5.9) |
| Direction accuracy, 59 s test | 98.9% |

The last number comes from a 59 s test in which I looked in known directions. It's the share of frames where the tracker reported the direction I was looking, leaving out the first 0.6 s after each change as reaction time.

## Project structure

```
edge-impulse-fomo-eye-tracker/
├── firmware/
│   ├── main.py             the tracker, streaming over USB serial
│   ├── ei-model.tflite     the FOMO model (OpenMV library deployment)
│   └── ei-model.txt        its labels
├── host/
│   ├── gaze/               the gaze command: calibration, keys, mouse, logs, heatmaps
│   └── game/
│       ├── dungeon/        gaze dungeon
│       └── breakout.py     gaze game (Breakout)
├── hardware/               the frame's six STL parts
├── docs/
│   ├── protocol.md         the serial line format
│   └── data-collection.md  capturing a dataset with the frame
└── images/                 figures for this guide
```

## Troubleshooting

**`gaze` can't open the serial port.** OpenMV IDE still holds it. Disconnect the board in the IDE (or close the IDE) and try again.

**The game doesn't move.** On macOS, give your terminal Accessibility permission, then click the game window so it has keyboard focus.

**The iris isn't found, or the cross jumps around.** Check the IDE view: the eye should sit near the middle of the window, evenly lit. If it still struggles, your eye or your frame's position differs from my training data, so retrain on your own images (Step 2, Option B).

## Going further

- **Point it at accessibility.** Five directions are enough to drive an on-screen keyboard or a switch-access menu, and the tracker reports blinks (state `B`), which could become a click.
- **Attention heatmaps.** `gaze log` records the gaze stream, and `gaze heatmap-screen` paints it over a screen recording, region by region rather than word by word. The [host README](https://github.com/SamuelAlexander/edge-impulse-fomo-eye-tracker/blob/main/host/README.md) has the commands, including a version for a head-mounted camera.
- **Try the gaze mouse** from the story (`gaze mouse`) and see the jitter for yourself.
