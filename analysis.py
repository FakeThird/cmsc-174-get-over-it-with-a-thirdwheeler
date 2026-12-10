import csv
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import ttest_rel, wilcoxon

rows = []
for path, overall, peak, pauses in csv.reader(open("logs/ratings.csv")):
    df = pd.read_csv(path)
    bad = pd.to_numeric(df["score"], errors="coerce").isna()
    ev, d = df[bad], df[~bad].astype({"score": float})
    rows.append(dict(session=path, mean=d.score.mean(), max=d.score.max(),
                     overall=int(overall), peak=int(peak),
                     n_pauses=int((ev.score == "PAUSE").sum()),
                     appropriate=pauses))
res = pd.DataFrame(rows)
print(res)
print("mean score vs overall rating:", spearmanr(res["mean"], res["overall"]))
print("max score vs peak rating:   ", spearmanr(res["max"], res["peak"]))