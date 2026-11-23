import numpy as np
from collections import Counter, deque
from face import FACE_KEYS

def _m(d, keys):
    return float(np.mean([d[k] for k in keys]))

class EventDetector:
    def __init__(self):
        self.counts = Counter()
        self.state = {}
        self.prev = None
        self.blinks, self.jitter, self.crossings = deque(), deque(), deque()
        self.was_blink = self.was_above = False
        self.yaw_hist = deque()

    def _fire(self, name, cond, now, hold=0.3, cooldown=5.0):
        st = self.state.setdefault(name, {"since": None, "last": -1e9})
        if not cond:
            st["since"] = None
            return []
        st["since"] = st["since"] or now
        if now - st["since"] >= hold and now - st["last"] >= cooldown:
            st["last"], st["since"] = now, None
            self.counts[name] += 1
            return [name]
        return []

    def update_no_face(self, now):
        return self._fire("face_lost", True, now, hold=3.0, cooldown=15.0)

    def update(self, feats, z, score, threshold, now, idle):
        ev = self._fire("face_lost", False, now)
        f = self._fire
        smile = _m(feats, ["mouthSmileLeft", "mouthSmileRight"])
        teeth = max(_m(z, ["mouthUpperUpLeft", "mouthUpperUpRight"]),
                    _m(z, ["mouthLowerDownLeft", "mouthLowerDownRight"]))
        brow = _m(z, ["browDownLeft", "browDownRight"])
        blink = _m(feats, ["eyeBlinkLeft", "eyeBlinkRight"])

        ev += f("snarl", teeth > 2.5 and smile < 0.3, now)
        ev += f("frown", _m(z, ["mouthFrownLeft", "mouthFrownRight"]) > 2.5, now)
        ev += f("nose_wrinkle", _m(z, ["noseSneerLeft", "noseSneerRight"]) > 2.5, now)
        ev += f("wide_eyes", _m(z, ["eyeWideLeft", "eyeWideRight"]) > 2.5, now)
        ev += f("brow_furrow", brow > 2.5, now, hold=0.5)
        ev += f("shout_face", z["jawOpen"] > 3 and brow > 1.5, now)
        ev += f("lip_press", _m(z, ["mouthPressLeft", "mouthPressRight"]) > 2.5, now, hold=0.5)
        ev += f("cheek_puff", z["cheekPuff"] > 3, now)
        ev += f("long_eye_closure", blink > 0.6, now, hold=1.0)
        ev += f("lean_in", z["face_scale"] > 2, now, hold=1.0, cooldown=10)
        ev += f("lean_back", z["face_scale"] < -2, now, hold=1.0, cooldown=10)
        ev += f("key_mashing", z["key_rate"] > 3, now, hold=0.5)
        ev += f("click_spam", z["click_rate"] > 3, now, hold=0.5)
        ev += f("mouse_jerk", z["mouse_speed"] > 3, now, hold=0.5)
        ev += f("idle", idle > 20, now, hold=0, cooldown=30)

        b = blink > 0.5
        if b and not self.was_blink: self.blinks.append(now)
        self.was_blink = b
        while self.blinks and now - self.blinks[0] > 5: self.blinks.popleft()
        ev += f("fast_blinking", len(self.blinks) >= 6, now, hold=0, cooldown=10)

        cur = np.array([feats[k] for k in FACE_KEYS])
        if self.prev is not None:
            self.jitter.append((now, float(np.abs(cur - self.prev).mean())))
        self.prev = cur
        while self.jitter and now - self.jitter[0][0] > 1.0: self.jitter.popleft()
        j = np.mean([x for _, x in self.jitter]) if self.jitter else 0.0
        ev += f("expression_jitter", j > 0.02, now, hold=0.5, cooldown=10)

        above = score >= threshold
        if above and not self.was_above: self.crossings.append(now)
        self.was_above = above
        while self.crossings and now - self.crossings[0] > 60: self.crossings.popleft()
        if len(self.crossings) >= 3:
            self.crossings.clear()
            self.counts["rapid_threshold"] += 1
            ev.append("rapid_threshold")
        return ev

    def update_pose(self, feats, z, hands, now):
        f = self._fire
        ev = f("hands_on_face", hands["hands_on_face"], now, hold=0.7, cooldown=10)
        if z is None:
            return ev
        ev += f("looking_away", abs(z["yaw"]) > 3, now, hold=1.5, cooldown=10)
        ev += f("head_drop", abs(z["pitch"]) > 3, now, hold=1.0, cooldown=10)
        ev += f("head_tilt", abs(z["roll"]) > 3, now, hold=1.0, cooldown=10)

        self.yaw_hist.append((now, feats["yaw"]))
        while self.yaw_hist and now - self.yaw_hist[0][0] > 2:
            self.yaw_hist.popleft()
        ys = [y for _, y in self.yaw_hist]
        d = np.diff(ys)
        d = d[np.abs(d) > 1.0]
        flips = int(np.sum(np.sign(d[1:]) != np.sign(d[:-1]))) if len(d) > 1 else 0
        ev += f("head_shake", (max(ys) - min(ys)) > 15 and flips >= 3, now, hold=0, cooldown=10)
        return ev