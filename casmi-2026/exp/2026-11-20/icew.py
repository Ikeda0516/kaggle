"""11-20 H-ICEW (PLAN.md): extra weight on ICE/GL inside same-formula groups of the chain's final 25 (slots kept)."""

import sys, json, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import metric as M, c2mix as X, cv2 as V
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
key = lru_cache(maxsize=None)(M.ik14)


@lru_cache(maxsize=None)
def form(s):
    m = Chem.MolFromSmiles(s)
    return CalcMolFormula(m) if m else None


W = "/home/yuma/kg/casmi"
SETS = {
    "cv2a": ("cv2a", "work/cv/cvtest_cv2a_answers.parquet"),
    "cv2b": ("cv2b", "work/cv/cvtest_cv2b_answers.parquet"),
    "np2b2": ("r492np2b", "work/chain/ans_np2b2.parquet"),
}


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def rerank(g, ice, gl, d):
    fs = [form(s) for s in g]
    out = list(g)
    for f in set(fs):
        idx = [i for i, x in enumerate(fs) if x == f]
        if len(idx) < 2:
            continue
        ks = [key(g[i]) for i in idx]
        a = np.array([ice.get(k, np.nan) for k in ks])
        b = np.array([gl.get(k, np.nan) for k in ks])
        za = np.nan_to_num(
            z(
                np.where(
                    np.isnan(a),
                    np.nanmean(a) if np.isfinite(a).any() else 0,
                    a,
                )
            )
        )
        zb = np.nan_to_num(
            z(
                np.where(
                    np.isnan(b),
                    np.nanmean(b) if np.isfinite(b).any() else 0,
                    b,
                )
            )
        )
        sc = z(-np.array(idx, float)) + d * (za + zb)
        order = [idx[j] for j in np.argsort(-sc, kind="stable")]
        for slot, src in zip(idx, order):
            out[slot] = g[src]
    return out


res = {}
for name, (run, ans) in SETS.items():
    sub = X.read_sub(f"{W}/work/base/{run}/submission.csv")
    a = pd.read_parquet(f"{W}/{ans}")
    sc = {
        n: {
            m: {key(s): v for s, v in dd.items() if v is not None}
            for m, dd in json.load(
                open(f"{W}/work/base/{run}/icegl/{n}_out.json")
            ).items()
        }
        for n in ("ice", "gl")
    }
    rows = []
    for mid, st, smi in zip(a.molecule_id, a.set, a.smiles):
        k = key(smi)
        g = sub.get(mid, [])
        r = {"set": st, "base": X.rr(g, k, key)}
        for d in (0.25, 0.5, 1, 2):
            r[d] = X.rr(
                rerank(g, sc["ice"].get(mid, {}), sc["gl"].get(mid, {}), d),
                k,
                key,
            )
        rows.append(r)
    res[name] = pd.DataFrame(rows)
best = max((0.25, 0.5, 1, 2), key=lambda d: res["cv2a"][d].mean())
print(
    "chosen on cv2a:",
    best,
    {d: round(res["cv2a"][d].mean(), 4) for d in (0.25, 0.5, 1, 2)},
    "base",
    round(res["cv2a"].base.mean(), 4),
)
for name in ("cv2b", "np2b2"):
    x = res[name]
    for g, y in list(x.groupby("set")) + [("all", x)]:
        p = V.paired(
            y[best].reset_index(drop=True),
            y.base.reset_index(drop=True),
            tau=0.005,
            w=1.0,
        )
        print(
            f"{name} {g:4s} n {len(y):3d} base {y.base.mean():.4f} icew {y[best].mean():.4f} diff {p['d']:+.4f} se {p['se']:.4f} mu {p['mu']:+.4f}"
        )
print(
    "record np2b2 all deltas:",
    {d: round(res["np2b2"][d].mean(), 4) for d in (0.25, 0.5, 1, 2)},
    "base",
    round(res["np2b2"].base.mean(), 4),
)
