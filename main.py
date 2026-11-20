import cv2, time
from face import FaceFeatures
from inputs import InputTracker
from baseline import Baseline

ff = FaceFeatures()
cap = cv2.VideoCapture(0)
t0, n = time.monotonic(), 0

inp = InputTracker(window=5.0)
base = Baseline(duration=60.0)
t0 = time.monotonic()
calibrating = True
    
while True:
    ok, frame = cap.read()
    if not ok: break
    face = ff.get(frame)
    feats = {**face, **inp.features()} if face else None

    if calibrating:
        if feats: base.add(feats)
        left = base.duration - (time.monotonic() - t0)
        cv2.putText(frame, f"Calibrating {left:.0f}s - play calmly", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if left <= 0:
            base.finalize()
            calibrating = False
    elif feats:
        z = base.z(feats)
        cv2.putText(frame, f"brow {z['browDownLeft']:.1f}  jaw {z['jawOpen']:.1f}  keys {z['key_rate']:.1f}",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imshow("thirdwheeler", frame)
    if cv2.waitKey(1) == 27: break

cap.release()
cv2.destroyAllWindows()