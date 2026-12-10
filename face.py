import cv2, time, mediapipe as mp
from pathlib import Path
import math
import numpy as np

FACE_KEYS = [
    "browDownLeft", "browDownRight", "eyeSquintLeft", "eyeSquintRight",
    "jawOpen", "mouthPressLeft", "mouthPressRight",
    "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "eyeWideLeft", "eyeWideRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight",
    "noseSneerLeft", "noseSneerRight",
    "eyeBlinkLeft", "eyeBlinkRight", "cheekPuff",
]

MODEL = Path(__file__).parent / "models" / "face_landmarker.task"

def _fix(a):
    return a - 180 * np.sign(a) if abs(a) > 90 else a

class FaceFeatures:
    def __init__(self, model_path=MODEL):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Missing model: {model_path}")
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            output_facial_transformation_matrixes=True,
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            output_face_blendshapes=True)
        self.lm = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
        self.box = None

    def get(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.lm.detect_for_video(img, int(time.monotonic() * 1000))
        if not res.face_blendshapes:
            self.box = None
            return None
        s = {b.category_name: b.score for b in res.face_blendshapes[0]}
        out = {k: s[k] for k in FACE_KEYS}
        lm = res.face_landmarks[0]
        out["face_scale"] = ((lm[263].x - lm[33].x) ** 2 + (lm[263].y - lm[33].y) ** 2) ** 0.5
        xs = [p.x for p in lm]
        ys = [p.y for p in lm]
        self.box = (min(xs), min(ys), max(xs), max(ys))

        m = np.array(res.facial_transformation_matrixes[0])[:3, :3]
        R = m / np.linalg.norm(m, axis=0)
        out["pitch"] = _fix(math.degrees(math.atan2(R[2, 1], R[2, 2])))
        out["yaw"] = _fix(math.degrees(math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))))
        out["roll"] = _fix(math.degrees(math.atan2(R[1, 0], R[0, 0])))
        return out