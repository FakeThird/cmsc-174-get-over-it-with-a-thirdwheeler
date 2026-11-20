import csv, time
from pathlib import Path

class SessionLogger:
    def __init__(self, folder="logs"):
        Path(folder).mkdir(exist_ok=True)
        self.t0 = time.monotonic()
        name = time.strftime("session_%Y%m%d_%H%M%S.csv")
        self.f = open(Path(folder) / name, "w", newline="")
        self.w = csv.writer(self.f)
        self.header = None

    def row(self, feats, score, paused):
        if self.header is None:
            self.header = ["t", "score", "paused"] + list(feats.keys())
            self.w.writerow(self.header)
        self.w.writerow([f"{time.monotonic() - self.t0:.2f}", f"{score:.2f}",
                         int(paused)] + [f"{v:.4f}" for v in feats.values()])

    def event(self, label):
        self.w.writerow([f"{time.monotonic() - self.t0:.2f}", label])

    def close(self):
        self.f.close()