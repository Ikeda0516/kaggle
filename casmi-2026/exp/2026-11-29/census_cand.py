"""Candidates for the screening: every family that makes a submission."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
import census_scan as S  # noqa: E402

D, NB = sys.argv[1], Path(sys.argv[2])
df = pd.read_parquet(f"{D}/notebooks.parquet")
m = sparse.load_npz(f"{D}/lines.npz").tocsr()
n = np.asarray(m.sum(1)).ravel()
df["n"] = n.astype(int)
sub, rd, train = [], [], []
for r in df.ref:
    d = NB / r.replace("/", "__")
    t, p = S.code_of(d)
    a = t + p
    sub.append(bool(re.search(r"submission\.csv|to_csv\(", a)))
    rd.append("test.parquet" in a or "sample_submission" in a)
    train.append("train.parquet" in a)
df["sub"], df["reads"], df["train"] = sub, rd, train
df["hidden"] = [
    "?" in (a.split(";") + b.split(";") + c.split(";"))
    for a, b, c in zip(df.data, df.kernels, df.models, strict=True)
]
df["kern"] = df.kernels.fillna("") != ""
df["mod"] = df.models.fillna("") != ""
df.to_parquet(f"{D}/cand.parquet", index=False)
ok = df[df["sub"] & df.reads & ~df.hidden & ~df.internet.fillna(False).astype(bool)]
print("submission makers", int((df["sub"] & df.reads).sum()), "visible inputs, offline", len(ok), "families", ok.family.nunique())
key = ok.data + "|" + ok.kernels.fillna("") + "|" + ok.models.fillna("")
print("distinct input sets", key.nunique(), "distinct (family, inputs)", (ok.family.astype(str) + key).nunique())
print("languages", ok.lang.value_counts().to_dict())
