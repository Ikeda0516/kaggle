# 11-29: from the census of public notebooks, the rarely used datasets and the most used kernel and model sources. usage: census_view2.py DIR
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import sparse

D = sys.argv[1]
df = pd.read_parquet(f"{D}/notebooks.parquet")
m = sparse.load_npz(f"{D}/lines.npz").tocsr()
n = np.asarray(m.sum(1)).ravel()
c = defaultdict(list)
for i, s in enumerate(df.data):
    for x in s.split(";"):
        if x and x != "?":
            c[x].append(i)
rest = sorted(((len(v), x) for x, v in c.items() if len(v) <= 12), reverse=True)
print("DATASETS used by <= 12:", len(rest))
for k, x in rest:
    i = c[x][0]
    print(k, x, "|", df.ref[i])
print("\nKERNEL SOURCES")
kc = Counter(x for s in df.kernels for x in s.split(";") if x)
for x, v in kc.most_common(70):
    print(v, x)
print("\nMODEL SOURCES")
mc = Counter(x for s in df.models for x in s.split(";") if x)
for x, v in mc.most_common(40):
    print(v, x)
hid = sum("?" in s.split(";") for s in df.data)
print("hidden inputs in", hid)
