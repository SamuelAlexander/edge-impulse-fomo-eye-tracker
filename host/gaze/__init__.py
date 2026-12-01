"""Host suite for the Nicla Vision wearable eye tracker.

Consumes the protocol-v1 serial stream (docs/protocol.md) and provides:
calibration, gaze mouse with dwell/blink click, gaze-to-keyboard mapping,
CSV logging, and heatmap rendering over screen recordings and POV video.
"""

__version__ = "0.1.0"
