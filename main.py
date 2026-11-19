import cv2, time
from face import FaceFeatures

ff = FaceFeatures()
cap = cv2.VideoCapture(0)
t0, n = time.monotonic(), 0
while True:
    ok, frame = cap.read()
    if not ok: break
    feats = ff.get(frame)
    n += 1
    fps = n / (time.monotonic() - t0)
    cv2.putText(frame, f"{fps:.1f} FPS  {feats}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.imshow("thirdwheeler", frame)
    if cv2.waitKey(1) == 27: break