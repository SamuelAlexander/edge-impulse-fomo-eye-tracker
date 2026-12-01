# Phase 1 — Dataset, model, and Edge Impulse Studio guide

**Where we are (2026-11-25):** an iris-only FOMO model exists (`firmware/ei-model.tflite`,
56 KB, 96×96 grayscale, labels `background`/`iris`) and runs on the Nicla at 15.2 Hz in
the new firmware. **Use it now to unblock the live tests.** Do the fresh dataset and
retrain (planned for the article's Studio walkthrough) **after the capture `WINDOW` is
final**. Tightening the window around the eye is the main lever for finer gaze, and a
new framing changes the iris's apparent size, so it needs a retrain anyway.

The live tests with the current model also settle two questions for the retrain:

1. Is detection weak at the gaze extremes or through blinks? Then weight those batches.
2. Is a `pupil` class worth adding? Only if the pupil is clearly visible in the frames.
   With dark irises in visible light the pupil/iris edge is often too faint to label
   consistently, and the iris centroid is a fine gaze proxy (the firmware falls back
   to `iris` automatically).

## Capture settings must match the firmware

The model only sees what `firmware/main.py` feeds it, so capture the dataset with the
same settings: **grayscale, QVGA, the same square `WINDOW`** (default 224×224, centered). Stay at QVGA: on the Nicla's sensor, VGA is a tighter crop, so a VGA window shows the iris about twice as large as the model expects.
In OpenMV IDE, run this while capturing with Tools → Dataset Editor:

```python
import csi
csi0 = csi.CSI()
csi0.reset()
csi0.pixformat(csi.GRAYSCALE)
csi0.framesize(csi.QVGA)
csi0.window((224, 224))   # same as WINDOW in firmware/main.py
csi0.vflip(False)         # same as VFLIP
csi0.hmirror(True)        # same as HMIRROR
while True:
    csi0.snapshot()
```

Square frames also make Studio's resize mode irrelevant (squash, fit-short, and
fit-long are identical on a square image), and match OpenMV 5, which stretches
non-square frames to the model input.

## Collection protocol

Wear the rig exactly as in the demos (same seating, same lighting where possible).
Roughly this mix, ~300–400 images total:

| Batch | Content | ~Images |
|---|---|---|
| Gaze grid | Fixate 9 screen positions (the calibration grid); hold each, capture several | 90 |
| Smooth roam | Follow your cursor as you move it slowly around the screen | 60 |
| Extremes | Far corners, max left/right/up/down, where FOMO usually gets weak | 60 |
| Blinks & squints | Half-closed, squinting, mid-blink | 40 |
| Lighting | Lamp on/off, window light from the side, screen-only glow | 60 |
| Negatives/edge | Eye closed, looking past the frame, rig slightly shifted | 30 |

- **Balance across directions.** A model trained mostly on centered gaze drifts at
  the edges, exactly where the mouse demo needs it.
- **Test set ~20%, from a separate session** (take the rig off and put it back on),
  so the score reflects rig-shift robustness.
- Screenshot as you go for the article: data acquisition, labeling queue, class balance.

## Labeling

- `iris`: a tight box around the colored disc, centered. FOMO learns the centroid
  from the box center, so centering matters more than tightness.
- `pupil` (optional, see above): only where its center is clear.
- Skip fully closed eyes. Those frames teach "no detection", which the tracker's
  `B`/`L` states rely on.

## Impulse and training

- **Image block: 96×96, grayscale. Do not go bigger.** On the Nicla the tensor arena
  for 96×96 is 237 KB of a ~368 KB heap; 128×128 needs roughly (128/96)² ≈ 1.8× that,
  which does not fit. A 96×96 input gives FOMO's 12×12 output grid; the firmware
  interpolates within it (sub-cell centroid).
- **Learning block: FOMO (MobileNetV2 0.35).** 66 ms per inference on the Nicla, which
  sets the ~15 Hz stream rate. If you want more speed, A/B MobileNetV2 0.1 and keep it
  only if `iris` F1 holds up.
- ~60 epochs, learning rate 0.001 is the usual sweet spot. Watch per-class F1.
- Record for the article: dataset size and balance, F1 per class (validation and test),
  INT8 model size, RAM, and Studio's latency estimate.

## Deployment

1. Studio → Deployment → **OpenMV library** (not "OpenMV firmware"). Unzip.
2. Replace `firmware/ei-model.tflite` and `firmware/ei-model.txt` with the new files.
   Studio's generated `ei_*.py` example is not needed. It also passes
   `load_to_fb=True`, which OpenMV 5 removed from `ml.Model`.
3. Copy the three files in `firmware/` onto the board's drive (see `firmware/README.md`).

## What "good enough" looks like

- Iris detected (state `T`) on ≥ 90% of open-eye frames in the IDE view
- The cross stays glued to the iris at the gaze extremes
- Blink → `hold` circle for a few frames → clean recovery, no teleporting track
- ~15 Hz in the IDE overlay; `gaze calibrate` reports a leave-one-out error under ~60 px
