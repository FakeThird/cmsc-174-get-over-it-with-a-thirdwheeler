import time
from collections import deque
from pynput import keyboard, mouse

SELF_KEY = keyboard.Key.f8   # self-reported frustration
FALL_KEY = keyboard.Key.f9   # big fall marker

class InputTracker:
    def __init__(self, window=10.0):
        self.window = window
        self.keys, self.clicks, self.moves = deque(), deque(), deque()
        self.self_reports = deque()
        self.falls = deque()
        self.last = time.monotonic()
        keyboard.Listener(on_press=self._key).start()
        mouse.Listener(on_click=self._click, on_move=self._move).start()

    def _click(self, x, y, button, pressed):
        self.last = time.monotonic()
        if pressed:
            self.clicks.append(time.monotonic())

    def _move(self, x, y):
        self.last = time.monotonic()
        self.moves.append((time.monotonic(), x, y))

    def _key(self, k):
        if k == SELF_KEY:
            self.self_reports.append(time.monotonic())
            return
        if k == FALL_KEY:
            self.falls.append(time.monotonic())
            return
        self.keys.append(time.monotonic())
        self.last = time.monotonic()

    def _prune(self, q, now, key=lambda e: e):
        while q and now - key(q[0]) > self.window:
            q.popleft()

    def features(self):
        now = time.monotonic()
        self._prune(self.keys, now)
        self._prune(self.clicks, now)
        self._prune(self.moves, now, key=lambda e: e[0])

        m = list(self.moves)
        dist = 0.0
        for a, b in zip(m, m[1:]):
            dist += ((b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2) ** 0.5

        return {
            "key_rate": len(self.keys) / self.window,
            "click_rate": len(self.clicks) / self.window,
            "mouse_speed": dist / self.window,
        }

    def idle_seconds(self):
        return time.monotonic() - self.last