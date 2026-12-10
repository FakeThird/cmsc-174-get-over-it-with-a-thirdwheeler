import csv, json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scoring import StressScorer
import config as C

W = 10.0
TH = C.SCORE_THRESHOLD
rng = np.random.default_rng(0)


def sessions():
    out = []
    for row in csv.reader(open("logs/ratings.csv")):
        if len(row) >= 18:
            out.append((row[0], int(row[16])))
    return out


def load(path):
    d = pd.read_csv(path)
    ev = pd.read_csv(path.replace(".csv", "_events.csv"))
    t = d.t.to_numpy(float)
    rep = ev.t[ev.event == "SELF_STRESS"].to_numpy(float)
    rep = rep[(rep >= t.min()) & (rep <= t.max())]
    return d, ev, t, rep


def crossings(t, s, th=TH):
    a = s >= th
    return t[1:][a[1:] & ~a[:-1]]


def agree(cross, reports, w=W):
    caught = sum(any(abs(c - r) <= w for c in cross) for r in reports)
    matched = sum(any(abs(c - r) <= w for r in reports) for c in cross)
    lead = [r - max(c for c in cross if 0 <= r - c <= w)
            for r in reports if any(0 <= r - c <= w for c in cross)]
    return caught, matched, lead


def chance_p(cross, reports, t, n=1000):
    if len(reports) == 0:
        return float("nan")
    real = agree(cross, reports)[0]
    t0, dur = t.min(), t.max() - t.min()
    null = [agree(cross, t0 + (reports - t0 + rng.uniform(0, dur)) % dur)[0]
            for _ in range(n)]
    return float(np.mean(np.array(null) >= real))


def replay(path, w_face, w_input):
    b = json.load(open(path.replace(".csv", "_baseline.json")))
    d = pd.read_csv(path)
    X = (d[b["keys"]].to_numpy(float) - np.array(b["mean"])) / np.array(b["std"])
    sc = StressScorer(w_face=w_face, w_input=w_input, threshold=TH, hold=C.SCORE_HOLD)
    s = np.array([sc.update(dict(zip(b["keys"], x)), now=tt)
                  for x, tt in zip(X, d.t)])
    return d.t.to_numpy(float), s


rows, abl = [], []
for path, cond in sessions():
    d, ev, t, rep = load(path)
    s = d.score.to_numpy(float)
    cross = crossings(t, s)
    caught, matched, lead = agree(cross, rep)
    rows.append(dict(session=path.split("/")[-1].replace(".csv", ""),
                     cond="on" if cond else "off",
                     reports=len(rep), caught=caught,
                     crossings=len(cross), matched=matched,
                     mean_lead_s=np.mean(lead) if lead else np.nan,
                     chance_p=chance_p(cross, rep, t)))

    if cond == 0:  # ablation only on off sessions (no score resets)
        for name, wf, wi in [("face only", 1, 0), ("input only", 0, 1), ("combined", 0.6, 0.4)]:
            tt, ss = replay(path, wf, wi)
            cr = crossings(tt, ss)
            c, m, _ = agree(cr, rep)
            abl.append(dict(scorer=name, reports=len(rep), caught=c,
                            crossings=len(cr), matched=m))

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("--- Agreement per session (logged score) ---")
print(res.round(3))
print(f"\nAll sessions: reports caught {res.caught.sum()} of {res.reports.sum()}, "
      f"crossings matched {res.matched.sum()} of {res.crossings.sum()}")

if abl:
    a = pd.DataFrame(abl).groupby("scorer")[["reports", "caught", "crossings", "matched"]].sum()
    print("\n--- Ablation (off sessions, summed) ---")
    print(a)

print("\n--- Timing (all sessions) ---")
ms, fp = [], []
for path, _ in sessions():
    d = pd.read_csv(path)
    if "track_ms" in d:
        ms.append(d.track_ms.mean())
    fp.append(d.fps.mean())
if ms:
    print(f"tracking: {np.mean(ms):.1f} ms per frame (sessions range {min(ms):.1f}-{max(ms):.1f})")
print(f"frame rate: {np.mean(fp):.1f} fps")

if len(sys.argv) > 1:
    path = sys.argv[1]
    d, ev, t, rep = load(path)
    t_rel = t - t.min()
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.plot(t_rel, d.score, lw=0.8, label="Stress score")
    ax.axhline(TH, ls="--", c="gray", lw=0.8, label="Threshold")
    for i, r in enumerate(rep - t.min()):
        ax.axvline(r, c="red", lw=0.6, label="Self-report (F8)" if i == 0 else None)
    for i, p in enumerate(ev.t[ev.event.isin(["PAUSE", "WOULD_PAUSE"])] - t.min()):
        ax.axvline(p, c="black", ls=":", lw=0.8, label="Pause" if i == 0 else None)
    ax.set_xlabel("Time since calibration (s)")
    ax.set_ylabel("Stress score")
    ax.legend(fontsize=7, loc="upper right")
    fig.savefig("fig_timeline.pdf", bbox_inches="tight")
    print("\nSaved fig_timeline.pdf")