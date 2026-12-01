"""Parser for the device's protocol-v1 lines (docs/protocol.md)."""

from dataclasses import dataclass


@dataclass
class GazeSample:
    t_host: float   # host epoch seconds, stamped on arrival
    t_ms: int       # device ticks_ms at capture
    x: float        # pupil x, frame pixels
    y: float        # pupil y, frame pixels
    conf: float     # 0..1
    state: str      # 'T' tracking / 'B' holding (blink) / 'L' lost


@dataclass
class DeviceInfo:
    version: int
    width: int
    height: int
    labels: list


def parse_line(line: str, t_host: float):
    """Parse one serial line. Returns GazeSample, DeviceInfo, ('D', dir) or None."""
    line = line.strip()
    if not line:
        return None
    parts = line.split(",")
    try:
        if parts[0] == "E" and len(parts) == 6:
            state = parts[5]
            if state not in ("T", "B", "L"):
                return None
            return GazeSample(
                t_host=t_host,
                t_ms=int(parts[1]),
                x=float(parts[2]),
                y=float(parts[3]),
                conf=float(parts[4]),
                state=state,
            )
        if parts[0] == "I" and len(parts) == 6 and parts[1] == "eye-tracker":
            return DeviceInfo(
                version=int(parts[2]),
                width=int(parts[3]),
                height=int(parts[4]),
                labels=parts[5].split("/"),
            )
        if parts[0] == "D" and len(parts) == 2:
            return ("D", parts[1])
    except (ValueError, IndexError):
        return None
    return None
