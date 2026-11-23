import time
import cv2
import mediapipe as mp
from pathlib import Path

MODEL = Path(__file__).parent / "models" / "hand_landmarker.task"
POINTS = [0, 4, 8, 12, 16, 20, 9]

class HandTracker:
    def __init__(self, model_path=MODEL):
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2)
        self.lm = mp.tasks.vision.HandLandmarker.create_from_options(opts)

    def get(self, frame_bgr, box, margin=0.1):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.lm.detect_for_video(img, int(time.monotonic() * 1000))
        on_face = False
        if box:
            x0, y0, x1, y1 = box
            w, h = x1 - x0, y1 - y0
            x0, x1, y0, y1 = x0 - margin * w, x1 + margin * w, y0 - margin * h, y1 + margin * h
            for hand in res.hand_landmarks:
                hits = sum(1 for i in POINTS
                           if x0 <= hand[i].x <= x1 and y0 <= hand[i].y <= y1)
                if hits >= 2:
                    on_face = True
        return {"n_hands": len(res.hand_landmarks), "hands_on_face": on_face}