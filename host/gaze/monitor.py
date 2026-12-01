"""Debug monitor: print the parsed stream with rate/state statistics.

The first thing to run against real hardware — if this looks right, everything
downstream has what it needs.
"""

import time


def run_monitor(source):
    info = source.info
    print(f"Device: protocol v{info.version}, frame {info.width}x{info.height}, "
          f"labels {'/'.join(info.labels)}")
    n = 0
    states = {"T": 0, "B": 0, "L": 0}
    window_start = time.time()
    try:
        for sample in source:
            n += 1
            states[sample.state] += 1
            print(f"\r{sample.state}  x={sample.x:6.1f}  y={sample.y:6.1f}  "
                  f"conf={sample.conf:.2f}", end="", flush=True)
            if time.time() - window_start >= 5.0:
                total = sum(states.values())
                rate = total / (time.time() - window_start)
                pct = {k: round(100 * v / total) for k, v in states.items()}
                print(f"\n[{rate:5.1f} Hz  T:{pct['T']}%  B:{pct['B']}%  L:{pct['L']}%]")
                states = {"T": 0, "B": 0, "L": 0}
                window_start = time.time()
    except KeyboardInterrupt:
        print(f"\nMonitor stopped after {n} samples.")
