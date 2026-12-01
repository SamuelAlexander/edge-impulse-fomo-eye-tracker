"""Eye→POV homography from click pairs.

Recording procedure (documented in host/README.md): wear the rig + POV camera,
run `gaze log`, press SPACE exactly at the sync event (a clap in view of the POV
camera), then fixate a distinct visible object and press `p` — repeat for 6+
objects spread around the view. This tool then shows the POV frame at each `p`
mark; you click where you were fixating, and the homography is fit and saved.

Keys in the click window:  click = accept   s = skip   q = finish early
"""

import statistics

import cv2
import numpy as np

from .loglib import load_log
from .mapping import GazeMap, fit_homography

PAIR_HALF_WINDOW_S = 0.35


def run_pov_calibration(video_path, log_path, cfg, sync_video_time):
    log = load_log(log_path)
    t_sync = log.mark_time("manual")
    if t_sync is None:
        raise RuntimeError("Log has no SPACE mark to sync on — re-record with a clap+SPACE")
    offset = t_sync - sync_video_time  # epoch = offset + video_time

    pair_marks = [t for t, lab in log.marks if lab == "pair"]
    if len(pair_marks) < 4:
        raise RuntimeError(f"Only {len(pair_marks)} 'p' marks in the log; need at least 4")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    clicked = {}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked["pt"] = (x, y)

    cv2.namedWindow("pov-calibrate")
    cv2.setMouseCallback("pov-calibrate", on_mouse)

    eye_pts, pov_pts = [], []
    done = False
    for i, t_mark in enumerate(pair_marks):
        if done:
            break
        near = log.samples_between(t_mark - PAIR_HALF_WINDOW_S, t_mark + PAIR_HALF_WINDOW_S)
        if len(near) < 3:
            print(f"pair {i + 1}: too few tracked samples near the mark, skipping")
            continue
        ex = statistics.median(s[1] for s in near)
        ey = statistics.median(s[2] for s in near)

        cap.set(cv2.CAP_PROP_POS_FRAMES, int((t_mark - offset) * fps))
        ok, frame = cap.read()
        if not ok:
            print(f"pair {i + 1}: video frame out of range, skipping")
            continue

        label = f"pair {i + 1}/{len(pair_marks)}: click where you were looking (s=skip q=done)"
        cv2.putText(frame, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        clicked.pop("pt", None)
        cv2.imshow("pov-calibrate", frame)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if "pt" in clicked:
                eye_pts.append((ex, ey))
                pov_pts.append(clicked["pt"])
                print(f"pair {i + 1}: eye=({ex:.1f},{ey:.1f}) -> pov={clicked['pt']}")
                break
            if key == ord("s"):
                break
            if key == ord("q"):
                done = True
                break

    cap.release()
    cv2.destroyAllWindows()

    if len(eye_pts) < 4:
        raise RuntimeError(f"Only {len(eye_pts)} accepted pairs; need at least 4")

    H = fit_homography(np.asarray(eye_pts), np.asarray(pov_pts, dtype=float))
    gmap = GazeMap("homography", H, frame_size=(320, 240), screen_size=(vw, vh))
    gmap.save(cfg["pov_calibration_file"])
    print(f"Saved {cfg['pov_calibration_file']} from {len(eye_pts)} pairs")
    return 0
