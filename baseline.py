import numpy as np

MIN_STD = {"yaw": 3.0, "pitch": 3.0, "roll": 3.0}

class Baseline:
    def __init__(self, duration=60.0):
        self.duration = duration
        self.samples = []
        self.keys = None
        self.mean = None
        self.std = None

    def add(self, feats):
        self.samples.append(feats)

    def finalize(self):
        self.keys = list(self.samples[0].keys())
        arr = np.array([[s[k] for k in self.keys] for s in self.samples])
        self.mean = arr.mean(axis=0)
        mins = np.array([MIN_STD.get(k, 0.03) for k in self.keys])
        floor = np.maximum(0.1 * np.abs(self.mean), mins)
        self.std = np.maximum(arr.std(axis=0), floor)

    def z(self, feats):
        x = np.array([feats[k] for k in self.keys])
        return dict(zip(self.keys, (x - self.mean) / self.std))