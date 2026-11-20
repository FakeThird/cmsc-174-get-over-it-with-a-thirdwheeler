import cv2, time, csv
from face import FaceFeatures
from inputs import InputTracker
from baseline import Baseline
from scoring import StressScorer
from intervention import Intervention
from logger import SessionLogger
from triggers import EventDetector
from voicelines import VoiceLines

ff = FaceFeatures()
cap = cv2.VideoCapture(0)

inp = InputTracker(window=5.0)
base = Baseline(duration=60.0)
scorer = StressScorer()
iv = Intervention(process_name="notepad.exe", suspend=True, resume_score=20.0)
log = SessionLogger()
det = EventDetector()
vl = VoiceLines()

pauses = 0
score = 0.0
t0 = time.monotonic()
calibrating = True
last_event = ("", 0.0)

def do_resume():
    iv.resume()
    vl.say("resume", pauses, time.monotonic(), force=True)
    log.event("RESUME")
    scorer.score, scorer.above_since = 0.0, None

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        face = ff.get(frame)
        feats = {**face, **inp.features()} if face else None

        if calibrating:
            if feats:
                base.add(feats)
            left = base.duration - (time.monotonic() - t0)
            cv2.putText(frame, f"Calibrating {left:.0f}s - play calmly", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            if left <= 0:
                base.finalize()
                calibrating = False

        elif feats:
            z = base.z(feats)
            score = scorer.update(z)
            now = time.monotonic()
            for e in det.update(feats, z, score, scorer.threshold, now, inp.idle_seconds()):
                if not iv.paused:
                    vl.say(e, det.counts[e], now)
                log.event(e)
                last_event = (e, now)
            log.row(feats, score, iv.paused)
            cv2.putText(frame, f"stress {score:.0f}  sustained {scorer.sustained()}",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            if not iv.paused and scorer.sustained():
                pauses += 1
                iv.pause(vl.pick("pause", pauses)[0])
                log.event("PAUSE")
            elif iv.paused and iv.check_resume(score):
                do_resume()

        if not calibrating and not feats:
            now = time.monotonic()
            for e in det.update_no_face(now):
                if not iv.paused:
                    vl.say(e, det.counts[e], now)
                log.event(e)
                last_event = (e, now)

        if time.monotonic() - last_event[1] < 3:
            cv2.putText(frame, f"EVENT: {last_event[0]}", (10, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        vl.draw(frame, time.monotonic())
        cv2.imshow("thirdwheeler", frame)
        if iv.paused:
            iv.show(score)

        key = cv2.waitKey(1)
        if key == 27:
            break
        if key == ord("s"):
            log.event("SELF_STRESS")
        if key == ord("r") and iv.paused:
            do_resume()
finally:
    iv.resume()
    cap.release()
    cv2.destroyAllWindows()
    log.close()

print("Rate this session (1 = calm, 5 = very stressed)")
overall = input("Overall stress: ")
peak = input("Peak stress: ")
appropriate = input("Were the pauses appropriate? (y/n/na): ")

with open("logs/ratings.csv", "a", newline="") as f:
    csv.writer(f).writerow([log.f.name, overall, peak, appropriate])