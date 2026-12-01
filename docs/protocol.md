# Serial protocol v1 (Nicla Vision → host)

One-way ASCII stream over USB CDC (VCP), 115200 baud (baud is nominal — USB CDC ignores it),
newline-terminated lines. Human-readable on purpose: any serial monitor can debug it, and at
~30 lines/s of ~35 bytes the bandwidth is negligible (~1 KB/s).

## Lines

### `I` — info, at boot and every ~2 s

```
I,eye-tracker,1,<img_w>,<img_h>,<labels>
```

- `1` — protocol version
- `img_w`,`img_h` — size of the captured image the coordinates live in: the firmware's
  square capture window (default `240,240`)
- `labels` — model classes joined with `/`, background first, e.g. `background/iris`

Repeated every `INFO_PERIOD_MS` (2 s) so a host that opens the port after boot still
learns the frame size; the host waits for the first one before starting any mode.

### `E` — eye sample, one per processed frame (~15 Hz on the Nicla Vision)

```
E,<t_ms>,<x>,<y>,<conf>,<state>
```

- `t_ms` — device `time.ticks_ms()` at capture (wraps; host uses it only for inter-frame deltas)
- `x`,`y` — tracker-smoothed eye position (pupil, else iris), integer pixels in the
  capture window, after any mirror/flip config. Sub-cell: the firmware interpolates
  FOMO's 12×12 grid with a probability-weighted centroid, so values move smoothly
  instead of in whole-cell (20 px) steps
- `conf` — detection confidence `0.00`–`1.00` (last matched detection)
- `state` — one char:
  - `T` tracking — a detection matched this frame
  - `B` holding — no detection this frame, position frozen (blink or dropout), track alive
  - `L` lost — track expired (`x`,`y` are last known, or `0,0` if never tracked)

### `D` — discrete direction (only in `discrete`/`both` mode, on change only)

```
D,<dir>
```

`dir` ∈ `C`,`N`,`NE`,`E`,`SE`,`S`,`SW`,`W`,`NW` (deadzone-based 9-state). This is the
standalone mode used when no host is attached (e.g. driving a pan-tilt rig). The old
`H:A`/`V:W` two-axis protocol from the pre-revamp scripts is retired.

## Semantics the host derives (not sent by the device)

- **Blink click** — a contiguous run of `B` lasting `blink_min_ms`–`blink_max_ms`
  (defaults 250–1200 ms) that recovers to `T` = one deliberate blink. Natural blinks are
  mostly shorter; eyes-off-camera reads as `L`.
- **Timestamps** — host stamps each line with its own epoch time on arrival for logging and
  video sync; `t_ms` only orders frames within the device.

## Design notes

- Coordinates are raw-ish (frame space, not screen space) so ALL mapping/calibration lives
  on the host and can be re-fit without touching firmware.
- One line per frame even when nothing changes: constant rate makes host-side filtering,
  logging, and dropout detection trivial.
- CSV-ish ASCII beats binary here: debuggable, article-friendly, and orders of magnitude
  below the bandwidth where binary would matter.
- The firmware itself only `print()`s, so no custom USB channel is needed. On OpenMV 5.x
  the port speaks the framed "OpenMV Protocol V2" **only** when the host opens it at the
  magic baud rate 921600; at any other rate (we use 115200) it is a plain serial line
  carrying the REPL and `print()` output. The host refuses 921600 for that reason.
