import csv
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

rows = []
for row in csv.reader(open("logs/ratings.csv")):
    if len(row) < 18:
        continue  # old format
    path, rig_total, *rest = row
    tilt, reason, appr = int(rest[11]), rest[12], rest[13]
    cond, mood = int(rest[14]), int(rest[15])

    d = pd.read_csv(path)
    ev = pd.read_csv(path.replace(".csv", "_events.csv"))
    minutes = (d.t.max() - d.t.min()) / 60
    in_play = ev[(ev.t >= d.t.min()) & (ev.t <= d.t.max())]

    rows.append(dict(
        session=path.split("/")[-1].replace(".csv", ""),
        cond="on" if cond else "off",
        mood=mood,
        mean=d.score.mean(), max=d.score.max(),
        rig=int(rig_total), tilt=tilt, reason=reason, appropriate=appr,
        n_pauses=int((ev.event == "PAUSE").sum()),
        n_would=int((ev.event == "WOULD_PAUSE").sum()),
        self_per_min=(in_play.event == "SELF_STRESS").sum() / minutes,
        falls_per_min=(in_play.event == "FALL").sum() / minutes,
        track_ms=d.track_ms.mean() if "track_ms" in d else float("nan"),
        fps=d.fps.mean(),
    ))

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.round(2))

print("\n--- Session level (all sessions) ---")
print("mean score vs RIG :", spearmanr(res["mean"], res["rig"]))
print("max score  vs tilt:", spearmanr(res["max"], res["tilt"]))

print("\n--- On vs off (medians) ---")
cols = ["rig", "tilt", "self_per_min", "falls_per_min", "mean"]
print(res.groupby("cond")[cols].median().round(2))
on, off = res[res.cond == "on"], res[res.cond == "off"]
if len(on) and len(off):
    for c in cols:
        print(f"{c:14s}", mannwhitneyu(on[c], off[c]))

appr = res[res.cond == "on"].appropriate
print("\nPauses rated appropriate:", (appr == "y").sum(), "of", (appr != "na").sum(), "sessions")