# 11-24: the latest leaderboard CSV: medal lines (gold, silver, bronze), the top 15, the most common scores, the rank a given score would get.
import pandas as pd, glob, collections, sys

f = sorted(glob.glob("/home/yuma/kg/casmi/work/lb/*.csv"))[-1]
d = pd.read_csv(f)
n = len(d)
d = d.sort_values("Score", ascending=False).reset_index(drop=True)
print(f, "teams", n)
for name, k in [
    ("gold", 10 + int(0.002 * n)),
    ("silver 5%", int(0.05 * n)),
    ("bronze 10%", int(0.10 * n)),
]:
    print(name, "rank", k, "score", d.Score.iloc[k - 1])
print(d.head(15)[["TeamName", "Score"]].to_string())
print(collections.Counter(d.Score.round(3)).most_common(8))
for s in (0.505, 0.508, 0.510):
    print(
        s,
        "rank if",
        (d.Score > s).sum() + 1,
        "ties",
        (d.Score.round(3) == s).sum(),
    )
