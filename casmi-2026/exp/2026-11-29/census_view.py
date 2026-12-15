"""Summarise the census (families, data sources, distance to the base)."""

import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse

pd.set_option("display.width", 250, "display.max_colwidth", 60)
D = sys.argv[1]
df = pd.read_parquet(f"{D}/notebooks.parquet")
m = sparse.load_npz(f"{D}/lines.npz")
n = np.asarray(m.sum(1)).ravel()
print(len(df), "families", df.family.nunique(), "empty", int((n < 10).sum()))
print("no code lines:", int((n == 0).sum()), "| with data:", int((df.data != "").sum()))
size = df.family.value_counts()
print("family sizes:", size.head(15).tolist(), "singles", int((size == 1).sum()))
c = Counter(x for s in df.data for x in s.split(";") if x and x != "?")
print("datasets", len(c), "used by >=3:", sum(v >= 3 for v in c.values()))
for x, v in c.most_common(60):
    print(v, x)
