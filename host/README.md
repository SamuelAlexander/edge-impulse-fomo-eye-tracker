# Host suite

Python side of the eye tracker: consumes the Nicla Vision's serial stream
([protocol](../docs/protocol.md)) and provides calibration, the gaze mouse,
gaze-to-keyboard, logging, and heatmap rendering.

## Setup

```bash
cd host
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

This installs the `gaze` command into the venv (equivalent to `python -m gaze`,
but works from any directory). Hardware-free checks:
`tests/smoke.py` (math, protocol, logging, heatmap render) and
`tests/test_modes_headless.py` (calibrate, mouse, keys against a scripted fake eye,
with no real screen, cursor, or keys touched).

The UI uses **pygame-ce**, not `pygame`: pygame 2.6.1 installs on Python 3.14 without
a working font module, and both the calibration screen and the game need fonts.

**macOS permissions** (System Settings → Privacy & Security):
- **Accessibility** for your terminal — lets pynput move the cursor and press keys.
- **Input Monitoring** for your terminal — lets the logger/sim see SPACE/`p`/`b` keys.

## Commands

Everything runs as `python -m gaze <command>` from the `host/` directory.
Add `--source sim` to any live command to run without hardware — the simulator
synthesizes gaze from your physical mouse position (hold `b` to fake a blink).

```bash
python -m gaze monitor                 # first hardware check: watch the stream
python -m gaze calibrate               # 9-dot calibration -> calibration.json
python -m gaze mouse                   # gaze cursor, dwell+blink click
python -m gaze mouse --click dwell     # ... dwell only
python -m gaze calibrate-directions    # look center/left/right/up/down -> directions.json
python -m gaze keys                    # gaze -> arrow keys, thresholds fitted to your eye
python -m gaze game                    # bundled Breakout (drive it with keys mode)
python -m gaze dungeon                 # the dungeon from the demo video (drive it with keys mode)
python -m gaze init-config             # write gaze_config.json to edit thresholds
```

### Logging and heatmaps

Screen-recording heatmap (UX research):

```bash
python -m gaze log --flash --calibration calibration.json --out ux.csv
# start your screen recorder BEFORE this; the white flash is the sync point
python -m gaze heatmap-screen --video recording.mov --log ux.csv --summary ux.png
```

POV-video heatmap (wear the rig + action cam):

```bash
python -m gaze log --out walk.csv
#   clap in view of the POV camera and press SPACE at the same moment
#   then fixate 6+ distinct objects, pressing `p` at each
python -m gaze pov-calibrate --video pov.mp4 --log walk.csv --sync-video-time 12.4
python -m gaze heatmap-pov   --video pov.mp4 --log walk.csv --sync-video-time 12.4
```

(`--sync-video-time` is where the clap happens in the video; find it once in any
player. For screen recordings the flash is auto-detected.)

## Hand-off safety

In mouse mode, moving the physical mouse pauses gaze control for a moment —
you can always grab your machine back. Ctrl-C in the terminal stops any mode
and releases all held keys.
