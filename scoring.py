import time
import numpy as np

FACE_GROUPS = {
    "brow":   ["browDownLeft", "browDownRight"],
    "browUp": ["browInnerUp", "browOuterUpLeft", "browOuterUpRight"],
    "squint": ["eyeSquintLeft", "eyeSquintRight"],
    "wide":   ["eyeWideLeft", "eyeWideRight"],
    "jaw":    ["jawOpen"],
    "press":  ["mouthPressLeft", "mouthPressRight"],
}
INPUT_KEYS = ["key_rate", "click_rate", "mouse_speed"]

def _norm(z):
    return float(np.clip(z, 0, 3) / 3)

class StressScorer:
    def __init__(self, w_face=0.6, w_input=0.4, alpha=0.1,
                 threshold=30.0, hold=2.0):
        self.w_face, self.w_input = w_face, w_input
        self.alpha, self.threshold, self.hold = alpha, threshold, hold
        self.score = 0.0
        self.above_since = None
        self.face_c = self.inp_c = 0.0

    def update(self, z, now=None):
        if abs(z["face_scale"]) > 2:
            return self.score
        face_vals = [_norm(np.mean([z[k] for k in keys]))
                    for keys in FACE_GROUPS.values()]
        inp_vals = [_norm(z[k]) for k in INPUT_KEYS]
        face = np.mean(sorted(face_vals)[-2:])
        inp = np.mean(sorted(inp_vals)[-2:])
        self.face_c, self.inp_c = face, inp
        raw = 100 * (self.w_face * face + self.w_input * inp)
        self.score = self.alpha * raw + (1 - self.alpha) * self.score

        now = now if now is not None else time.monotonic()
        if self.score >= self.threshold:
            if self.above_since is None:
                self.above_since = now
        else:
            self.above_since = None
        return self.score

    def sustained(self):
        return (self.above_since is not None
                and time.monotonic() - self.above_since >= self.hold)