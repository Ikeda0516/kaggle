"""11-20 H-TOP2 (PLAN.md): swap the chain's rank 1 with rank 2/3 when they are isomers (same formula) and FLARE prefers the lower one by > theta.
theta and the model are chosen on cv2a; judged on cv2b and np2b2 (paired vs the chain, molecule bootstrap)."""

import sys, glob, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import cv2 as V
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")


@lru_cache(maxsize=None)
def form(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m else None


SETS = ("cv2a", "cv2b", "np2b2")
models = sorted(
    {
        f.split("flarechain_cand_")[1].rsplit("_492_", 1)[0]
        for f in glob.glob("oof/flarechain_cand_*_492_np2b2.parquet")
    }
)
D = {}
for s in SETS:
    fr = [
        pd.read_parquet(f"oof/flarechain_cand_{m}_492_{s}.parquet").assign(
            model=m
        )
        for m in models
    ]
    x = pd.concat(fr)
    x["z"] = x.groupby(["model", "molecule_id"]).s2.transform(
        lambda v: (v - v.mean()) / (v.std() + 1e-9)
    )
    D[s] = x


def rr_after(x, model, theta):
    out = []
    for mid, g in x[x.model == model].groupby("molecule_id"):
        g = g.sort_values("pos")
        st = g.set.iloc[0]
        sm = g.smiles.tolist()
        z = g.z.tolist()
        ans = g.isans.tolist()
        n = int(g.n_spec.iloc[0])
        order = list(range(len(sm)))
        if len(sm) >= 2 and n > 0:
            f1 = form(sm[0])
            best = 0
            for j in (1, 2):
                if (
                    j < len(sm)
                    and form(sm[j]) == f1
                    and z[j] - z[0] > theta
                    and (best == 0 or z[j] > z[best])
                ):
                    best = j
            if best:
                order = [best] + [k for k in order if k != best]
        r = next((i + 1 for i, k in enumerate(order) if ans[k]), 0)
        base = next((i + 1 for i, a in enumerate(ans) if a), 0)
        out.append((mid, st, 1 / r if r else 0.0, 1 / base if base else 0.0))
    return pd.DataFrame(out, columns=["mid", "set", "new", "base"])


for s in SETS:  # ensemble = mean z over models
    e = (
        D[s]
        .groupby(["molecule_id", "pos"])
        .agg(
            set=("set", "first"),
            smiles=("smiles", "first"),
            isans=("isans", "first"),
            n_spec=("n_spec", "first"),
            z=("z", "mean"),
        )
        .reset_index()
        .assign(model="ens")
    )
    D[s] = pd.concat([D[s], e])
grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
res = {}
for m in models + ["ens"]:
    for t in grid:
        res[(m, t)] = rr_after(D["cv2a"], m, t).new.mean()
(bm, bt) = max(res, key=res.get)
print(
    "chosen on cv2a:",
    bm,
    bt,
    "cv2a",
    round(res[(bm, bt)], 4),
    "| cv2a base",
    round(rr_after(D["cv2a"], bm, 99).base.mean(), 4),
)
for s in ("cv2b", "np2b2"):
    r = rr_after(D[s], bm, bt)
    for g, y in list(r.groupby("set")) + [("all", r)]:
        p = V.paired(
            y.new.reset_index(drop=True),
            y.base.reset_index(drop=True),
            tau=0.005,
            w=1.0,
        )
        print(
            f"{s} {g:4s} n {len(y):3d} base {y.base.mean():.4f} top2 {y.new.mean():.4f} diff {p['d']:+.4f} se {p['se']:.4f} mu {p['mu']:+.4f}"
        )
print(
    "per model best theta on cv2a:",
    {m: max(grid, key=lambda t: res[(m, t)]) for m in models + ["ens"]},
)
for m in models + ["ens"]:  # record only (not for selection)
    t = max(grid, key=lambda t: res[(m, t)])
    q = rr_after(D["np2b2"], m, t)
    print(
        f"  record {m:16s} theta {t}: np2b2 {q.new.mean():.4f} vs {q.base.mean():.4f}"
    )
