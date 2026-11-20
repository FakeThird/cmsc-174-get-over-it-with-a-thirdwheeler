import atexit, random
import cv2, mss, numpy as np, psutil

WIN = "get over it"
MESSAGES = [
    "Breathe in for 4, hold for 4, out for 6.",
    "The game will still be here. Unclench your jaw.",
    "Falling is part of the climb. Drop your shoulders.",
    "Look away from the screen for 10 seconds.",
]

class Intervention:
    def __init__(self, process_name=None, suspend=False,
                 resume_score=20.0, calm_hold=5.0):
        self.process_name, self.suspend = process_name, suspend
        self.resume_score, self.calm_hold = resume_score, calm_hold
        self.paused, self.calm_since = False, None
        self.msg, self.bg, self.suspended = "", None, []
        atexit.register(self.resume)

    def pause(self, msg=None):
        self.paused, self.calm_since = True, None
        self.msg = msg or random.choice(MESSAGES)
        self.msg = random.choice(MESSAGES)
        with mss.mss() as sct:
            shot = np.array(sct.grab(sct.monitors[1]))[:, :, :3]
        self.bg = (shot * 0.25).astype(np.uint8)
        if self.suspend and self.process_name:
            for p in psutil.process_iter(["name"]):
                if (p.info["name"] or "").lower() == self.process_name.lower():
                    try:
                        p.suspend(); self.suspended.append(p)
                    except psutil.Error:
                        pass
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)

    def resume(self):
        for p in self.suspended:
            try: p.resume()
            except psutil.Error: pass
        self.suspended.clear()
        if self.paused:
            try: cv2.destroyWindow(WIN)
            except cv2.error: pass
        self.paused = False

    def check_resume(self, score):
        import time
        now = time.monotonic()
        if score <= self.resume_score:
            self.calm_since = self.calm_since or now
            return now - self.calm_since >= self.calm_hold
        self.calm_since = None
        return False

    def _center(self, img, text, y, scale, color, thick):
        w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
        cv2.putText(img, text, ((img.shape[1] - w) // 2, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)

    def show(self, score):
        img = self.bg.copy()
        h = img.shape[0]
        self._center(img, "GET OVER IT", h // 2, 4.0, (255, 255, 255), 8)
        self._center(img, self.msg, h // 2 + 80, 1.0, (200, 200, 200), 2)
        self._center(img, f"stress {score:.0f}", h // 2 + 140, 0.8, (120, 120, 120), 1)
        self._center(img, "[R] to continue", h - 60, 0.9, (150, 150, 150), 2)
        cv2.imshow(WIN, img)