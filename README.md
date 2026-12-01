# Wearable Eye Tracker — FOMO on the Arduino Nicla Vision

> **Status: revamp in progress (2026-07).** This README is a placeholder; the full
> clawrophyll-style write-up lands in Phase 6, once real metrics and media exist.
> The plan of record is [PLAN.md](PLAN.md).

A wearable eye tracker that runs all of its ML on-device: a Nicla Vision on a 3D-printed
glasses frame detects the pupil and iris with an Edge Impulse FOMO model and streams the
gaze point over USB serial. A Python host suite turns that into a calibrated gaze mouse
with dwell/blink click, gaze-to-keyboard game control, and attention heatmaps over screen
recordings and POV video.

## Layout

| Path | What |
|---|---|
| [`PLAN.md`](PLAN.md) | Scope, architecture, phases — read this first |
| [`docs/protocol.md`](docs/protocol.md) | Device→host serial protocol (frozen, v1) |
| [`docs/data-collection.md`](docs/data-collection.md) | Dataset + Edge Impulse Studio guide (Phase 1) |
| [`firmware/`](firmware/) | Canonical OpenMV MicroPython script for the Nicla Vision |
| [`host/`](host/) | Python suite: calibrate, mouse, keys, log, heatmaps, mini-game |
| [`hardware/`](hardware/) | 3D-printed rig files (to be added) |
| [`media/`](media/) | Write-up images and clips (to be added) |
| [`archive/`](archive/) | Pre-revamp scripts, firmware bins, and drafts (superseded) |
