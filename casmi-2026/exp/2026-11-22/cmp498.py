# 11-22: the 0.498 public notebook vs the base chain (0.492) on the CV sets cv2a/cv2b: per-molecule RR difference, bootstrap SE, by set.
import pandas as pd, numpy as np

rng = np.random.default_rng(0)
D = []
for s in ["cv2a", "cv2b"]:
    a = pd.read_parquet(f"oof/base_{s}_final.parquet")
    b = pd.read_parquet(f"oof/base_{s}_r498.parquet")
    if s == "cv2a":
        print(a.columns.tolist(), b.columns.tolist())
    rr = [
        c for c in a.columns if c.lower() in ("rr", "mrr", "score", "recip")
    ][0]
    m = a.merge(b, on="molecule_id", suffixes=("_492", "_498"))
    m["d"] = m[rr + "_498"] - m[rr + "_492"]
    m["cv"] = s
    st = [c for c in a.columns if c in ("set", "group")][0]
    m["set"] = m[st + "_492"]
    D.append(m)
m = pd.concat(D)


def bs(d):
    d = np.asarray(d)
    return d.mean(), np.std(
        [rng.choice(d, len(d)).mean() for _ in range(2000)]
    )


print(
    "all n%d mu %+.4f se %.4f" % (len(m), *bs(m.d)),
    "up",
    (m.d > 0).sum(),
    "down",
    (m.d < 0).sum(),
)
for k, g in m.groupby("set"):
    print(
        k,
        "n%d mu %+.4f se %.4f" % (len(g), *bs(g.d)),
        "up",
        (g.d > 0).sum(),
        "down",
        (g.d < 0).sum(),
    )
for k, g in m.groupby("cv"):
    print(k, "mu %+.4f se %.4f" % bs(g.d))
