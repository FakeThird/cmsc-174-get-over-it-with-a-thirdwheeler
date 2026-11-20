import json, random, time, textwrap
from pathlib import Path
import cv2

try:
    import winsound
except ImportError:
    winsound = None

class VoiceLines:
    def __init__(self, path="lines.json", voice_dir="voice", cooldown=8.0, show=5.0):
        self.lines = json.loads(Path(path).read_text(encoding="utf-8"))
        self.dir = Path(voice_dir)
        self.cooldown, self.show = cooldown, show
        self.last_time = -1e9
        self.last_idx = {}
        self.text, self.until = "", 0.0

    def pick(self, event, count):
        tiers = self.lines.get(event)
        if not tiers:
            return None, None
        ok = [int(k) for k in tiers if int(k) <= count]
        if not ok:
            return None, None
        tier = max(ok)
        pool = tiers[str(tier)]
        idx = random.randrange(len(pool))
        if len(pool) > 1 and idx == self.last_idx.get(event):
            idx = (idx + 1) % len(pool)
        self.last_idx[event] = idx
        self._audio = self.dir / f"{event}_{tier}_{idx}.wav"
        return pool[idx], self._audio

    def say(self, event, count, now, force=False):
        if not force and now - self.last_time < self.cooldown:
            return None
        text, wav = self.pick(event, count)
        if text is None:
            return None
        self.last_time, self.text, self.until = now, text, now + self.show
        if winsound and wav.exists():
            winsound.PlaySound(str(wav), winsound.SND_ASYNC | winsound.SND_FILENAME)
        return text

    def draw(self, frame, now):
        if now > self.until:
            return
        h = frame.shape[0]
        for i, line in enumerate(textwrap.wrap(self.text, 50)):
            cv2.putText(frame, line, (10, h - 60 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)