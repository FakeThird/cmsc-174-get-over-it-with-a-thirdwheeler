import cv2, random, time
import numpy as np
import psutil

MESSAGES = [
    "Breathe in for 4, hold for 4, out for 6.",
    "The game will still be here. Unclench your jaw.",
    "Falling is part of the climb. Drop your shoulders.",
    "Look away from the screen for 10 seconds.",
]

class Intervention:
    def __init__(self, process_name=None, resume_score=8.0, calm_hold=5.0):
        self.process_name = process_name
        self.resume_score = resume_score
        self.calm_hold = calm_hold
        self.paused = False
        self.calm_since = None
        self.msg = ""

    def _procs(self):
        if not self.process_name:
            return []
        return [p for p in psutil.process_iter(["name"])
                if (p.info["name"] or "").lower() == self.process_name.lower()]

    def pause(self):
        self.paused, self.calm_since = True, None
        self.msg = random.choice(MESSAGES)
        for p in self._procs():
            p.suspend()
        cv2.setWindowProperty("thirdwheeler", cv2.WND_PROP_TOPMOST, 1)

    def resume(self):
        for p in self._procs():
            p.resume()
        self.paused = False

    def check_resume(self, score):
        now = time.monotonic()
        if score <= self.resume_score:
            self.calm_since = self.calm_since or now
            return now - self.calm_since >= self.calm_hold
        self.calm_since = None
        return False

    def draw(self, score, size=(480, 854)):
        img = np.zeros((size[0], size[1], 3), np.uint8)
        cv2.putText(img, "PAUSED - calm down first", (40, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(img, self.msg, (40, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(img, f"stress {score:.0f} (resume at <= {self.resume_score:.0f})",
                    (40, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.putText(img, "press R to force resume", (40, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        return img