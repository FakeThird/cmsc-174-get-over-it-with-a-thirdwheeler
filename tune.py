import sys
import pandas as pd

df = pd.read_csv(sys.argv[1], on_bad_lines="skip")
s = pd.to_numeric(df["score"], errors="coerce").dropna()
print(s.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]))