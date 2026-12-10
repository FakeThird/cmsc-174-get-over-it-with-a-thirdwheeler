import cv2, time, csv
from face import FaceFeatures
from inputs import InputTracker
from baseline import Baseline
from scoring import StressScorer
from intervention import Intervention
from logger import SessionLogger
from triggers import EventDetector
from voicelines import VoiceLines
from hands import HandTracker
import config as C

ff = FaceFeatures()
cap = cv2.VideoCapture(0)

inp = InputTracker(window=C.INPUT_WINDOW)
base = Baseline(duration=C.CALIB_SECONDS)
scorer = StressScorer(threshold=C.SCORE_THRESHOLD, hold=C.SCORE_HOLD)
iv = Intervention(process_name=C.GAME_PROCESS, suspend=True,
                  resume_score=C.RESUME_SCORE, calm_hold=C.CALM_HOLD)
vl = VoiceLines(cooldown=C.VOICE_COOLDOWN)
log = SessionLogger()
det = EventDetector()
hands = HandTracker()

pauses = 0
score = 0.0
t0 = time.monotonic()
calibrating = True
last_event = ("", 0.0)
show_debug = False
fps, t_prev = 0.0, time.monotonic()
last_z = {}

def do_resume():
    iv.resume()
    vl.say("resume", pauses, time.monotonic(), force=True)
    log.event("RESUME")
    scorer.score, scorer.above_since = 0.0, None

def draw_debug(frame, fps, z, counts):
    top = sorted(z.items(), key=lambda kv: -abs(kv[1]))[:5]
    lines = [f"FPS {fps:.0f}"]
    lines += [f"{k} {v:+.1f}" for k, v in top]
    lines += [f"{k}: {v}" for k, v in counts.most_common(6)]
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 75 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t_now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-3)
        t_prev = t_now

        face = ff.get(frame)
        hinfo = hands.get(frame, ff.box)
        feats = {**face, **inp.features()} if face else None

        if time.monotonic() - t0 < C.WARMUP_SECONDS:
            cv2.putText(frame, "Warm-up", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        else:
            if feats: base.add(feats)

        if calibrating:
            if feats:
                base.add(feats)
            left = t0 + WARMUP_SECONDS
            cv2.putText(frame, f"Calibrating {left:.0f}s - play calmly", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            if left <= 0:
                base.finalize()
                base.save(log.f.name.replace(".csv", "_baseline.json"))
                calibrating = False

        elif feats:
            z = base.z(feats)
            last_z = z
            score = scorer.update(z)
            now = time.monotonic()
            events = (det.update(feats, z, score, scorer.threshold, now, inp.idle_seconds())
                      + det.update_pose(feats, z, hinfo, now))
            for e in events:
                if not iv.paused:
                    vl.say(e, det.counts[e], now)
                log.event(e)
                last_event = (e, now)
            log.row({**feats, "face_c": scorer.face_c, "inp_c": scorer.inp_c, "fps": fps}, score, iv.paused)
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
            events = det.update_no_face(now) + det.update_pose(None, None, hinfo, now)
            for e in events:
                if not iv.paused:
                    vl.say(e, det.counts[e], now)
                log.event(e)
                last_event = (e, now)

        if time.monotonic() - last_event[1] < 3:
            cv2.putText(frame, f"EVENT: {last_event[0]}", (10, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        if show_debug and not calibrating:
            draw_debug(frame, fps, last_z, det.counts)

        vl.draw(frame, time.monotonic())
        cv2.imshow("thirdwheeler", frame)
        if iv.paused:
            iv.show(score)

        key = cv2.waitKey(1)
        if key == 27:
            break
        if key == ord("s"):
            log.event("SELF_STRESS")
        if key == ord("d"):
            show_debug = not show_debug
        if key == ord("r") and iv.paused:
            do_resume()
finally:
    iv.resume()
    cap.release()
    cv2.destroyAllWindows()
    log.close()

RIG = ["annoyed","irritated","angry","frustrated","upset more easily",
       "tension in my body","heart beating faster","involuntary bodily reactions",
       "powerless","helpless","disappointed"]
print("Compared to how you usually play, how often did you notice: (1=Never .. 5=Very often)")
rig = [int(input(f"  I feel {q}: ")) for q in RIG]
tilt_freq = int(input("How often did you tilt this session? (1-5): "))
tilt_int  = int(input("How intense was the tilt? (1-5): "))
reason    = input("Main reason you played: fun / win / improve: ")
appropriate = input("Were the pauses appropriate? (y/n/na): ")

with open("logs/ratings.csv", "a", newline="") as f:
    csv.writer(f).writerow([log.f.name, sum(rig), *rig, tilt_freq + tilt_int, reason, appropriate])

with open("logs/event_counts.csv", "a", newline="") as f:
    w = csv.writer(f)
    for k, v in det.counts.items():
        w.writerow([log.f.name, k, v])