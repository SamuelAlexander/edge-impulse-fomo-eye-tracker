"""Reading gaze log CSVs (written by logger.py) for the offline tools."""

import csv
from dataclasses import dataclass


@dataclass
class LogData:
    samples: list   # rows: (t_host, x, y, conf, state, sx, sy)  sx/sy may be None
    marks: list     # rows: (t_host, label)

    def mark_time(self, label):
        for t, lab in self.marks:
            if lab == label:
                return t
        return None

    def samples_between(self, t0, t1, tracked_only=True):
        return [s for s in self.samples
                if t0 <= s[0] <= t1 and (not tracked_only or s[4] == "T")]


def load_log(path):
    samples, marks = [], []
    with open(path) as f:
        for row in csv.reader(l for l in f if not l.startswith("#")):
            if not row:
                continue
            if row[0] == "E":
                sx = float(row[7]) if len(row) > 8 else None
                sy = float(row[8]) if len(row) > 8 else None
                samples.append((float(row[1]), float(row[3]), float(row[4]),
                                float(row[5]), row[6], sx, sy))
            elif row[0] == "M":
                marks.append((float(row[1]), row[2]))
    return LogData(samples, marks)
