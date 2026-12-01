"""CLI dispatch: python -m gaze <command> [options]

Commands:
  monitor          print the parsed gaze stream (first hardware check)
  calibrate        fullscreen N-point calibration -> calibration.json
  calibrate-directions
                   look center/left/right/up/down -> directions.json (for keys)
  mouse            gaze cursor with dwell/blink click (needs calibration)
  keys             gaze -> keyboard (uses directions.json if present)
  log              record CSV (marks: SPACE=manual, p=pair; --flash for sync)
  heatmap-screen   render heatmap over a screen recording
  pov-calibrate    click-pair tool -> pov_calibration.json
  heatmap-pov      render heatmap over POV video
  game             launch the bundled Breakout (reads OS cursor / arrow keys)
  init-config      write gaze_config.json with defaults

Common options:
  --source serial|sim|replay:PATH   (default serial)
  --port /dev/tty.usbmodemXXX       serial port override
  --config PATH                     config JSON (default gaze_config.json)
"""

import argparse
import sys

from .config import load_config, write_default_config
from .mapping import GazeMap
from .source import make_source


def _add_common(p):
    p.add_argument("--source", default="serial", help="serial | sim | replay:PATH")
    p.add_argument("--port", default=None)
    p.add_argument("--config", default=None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gaze", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("monitor", "calibrate", "calibrate-directions", "keys"):
        _add_common(sub.add_parser(name))

    p = sub.add_parser("mouse")
    _add_common(p)
    p.add_argument("--click", default="both", choices=["dwell", "blink", "both", "none"])
    p.add_argument("--calibration", default=None)

    p = sub.add_parser("log")
    _add_common(p)
    p.add_argument("--out", default="session.csv")
    p.add_argument("--flash", action="store_true", help="fullscreen sync flash at start")
    p.add_argument("--calibration", default=None,
                   help="if given, screen coords are logged alongside frame coords")

    p = sub.add_parser("heatmap-screen")
    p.add_argument("--video", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--summary", default=None, help="also write a cumulative PNG")
    p.add_argument("--sync-video-time", type=float, default=None,
                   help="video time (s) of the sync flash; omit to auto-detect")
    p.add_argument("--config", default=None)

    p = sub.add_parser("pov-calibrate")
    p.add_argument("--video", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--sync-video-time", type=float, required=True,
                   help="video time (s) of the sync event matching the first manual mark")
    p.add_argument("--config", default=None)

    p = sub.add_parser("heatmap-pov")
    p.add_argument("--video", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--summary", default=None)
    p.add_argument("--sync-video-time", type=float, required=True)
    p.add_argument("--config", default=None)

    sub.add_parser("game")
    p = sub.add_parser("dungeon", help="the dungeon game from the demo video (play it with `gaze keys`)")
    p.add_argument("--fps", type=int, default=15, help="game steps per second (15 = camera rate)")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--level", default="D")
    sub.add_parser("init-config")

    args = ap.parse_args(argv)
    cfg = load_config(getattr(args, "config", None))

    if args.cmd == "init-config":
        print(f"Wrote {write_default_config()}")
        return 0

    if args.cmd == "game":
        from game.breakout import main as game_main

        return game_main()

    if args.cmd == "dungeon":
        from game.dungeon.play import main as dungeon_main

        return dungeon_main(["--fps", str(args.fps), "--scale", str(args.scale), "--level", args.level])

    if args.cmd in ("monitor", "calibrate", "calibrate-directions", "mouse", "keys", "log"):
        source = make_source(args.source, port=args.port)
        try:
            if args.cmd == "monitor":
                from .monitor import run_monitor

                run_monitor(source)
            elif args.cmd == "calibrate":
                from .calibrate import run_calibration

                run_calibration(source, cfg, cfg["calibration_file"])
            elif args.cmd == "calibrate-directions":
                from .directions import run_direction_calibration

                run_direction_calibration(source, cfg, cfg["directions_file"])
            elif args.cmd == "mouse":
                from .mouse import run_mouse

                gmap = GazeMap.load(args.calibration or cfg["calibration_file"])
                run_mouse(source, cfg, gmap, click_mode=args.click)
            elif args.cmd == "keys":
                from .directions import load_directions
                from .keys import run_keys

                run_keys(source, cfg, directions=load_directions(cfg["directions_file"]))
            elif args.cmd == "log":
                from .logger import run_logger

                gmap = None
                calib = args.calibration
                if calib:
                    gmap = GazeMap.load(calib)
                run_logger(source, cfg, args.out, gmap=gmap, flash=args.flash)
        finally:
            source.close()
        return 0

    if args.cmd == "heatmap-screen":
        from .heatmap import render_screen_heatmap

        return render_screen_heatmap(args.video, args.log, cfg, out=args.out,
                                     summary=args.summary,
                                     sync_video_time=args.sync_video_time)
    if args.cmd == "pov-calibrate":
        from .povcal import run_pov_calibration

        return run_pov_calibration(args.video, args.log, cfg, args.sync_video_time)
    if args.cmd == "heatmap-pov":
        from .heatmap import render_pov_heatmap

        return render_pov_heatmap(args.video, args.log, cfg, out=args.out,
                                  summary=args.summary,
                                  sync_video_time=args.sync_video_time)
    return 1


if __name__ == "__main__":
    sys.exit(main())
