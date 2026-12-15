#!/usr/bin/env python3
"""11-25 H-POPX (PLAN.md, E-05): chain 0.492's 25 re-ordered by z(-rank) + lam z(log1p(n_pmid) + log1p(n_patent)) (PubChem Extras, lab server),
lam crossed between cv2a and cv2b; np2b2 with the lam chosen on cv2a+cv2b. Missing from PubChem = 0 counts."""

import sys
import numpy as np, pandas as pd

sys.path.insert(0, "/mnt/c/Users/xlq/large/kg/casmi/tools")
import metric as M

C = "/home/yuma/kg/casmi/work/chain"
LAMS = [0.0, 0.1, 0.25, 0.5, 1.0]
rng = np.random.default_rng(0)
K = pd.read_parquet(f"{C}/popx_keys.parquet")
P = pd.read_parquet(f"{C}/popx_sub.parquet").set_index("ik14")
pop = {
    s: float(np.log1p(P.n_pmid.get(k, 0)) + np.log1p(P.n_patent.get(k, 0)))
    for s, k in zip(K.smiles, K.sik14)
}


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def run(sub, ans):
    s = pd.read_csv(f"{C}/{sub}.csv")
    L = {
        m: [t.strip() for t in str(v).split(";")[:25]]
        for m, v in zip(s.iloc[:, 0], s.iloc[:, 1].fillna(""))
    }
    a = pd.read_parquet(f"{C}/{ans}.parquet")
    rows = []
    for m, st, smi in zip(a.molecule_id, a.set, a.smiles):
        g = L.get(m, [])
        k = M.ik14(smi)
        hit = np.array(
            [M.ik14(t) == k if t and len(t) < 2000 else False for t in g]
        )
        r = []
        for lam in LAMS:
            if not hit.any():
                r.append(0.0)
                continue
            o = np.argsort(
                -(
                    z(-np.arange(len(g)))
                    + lam * z([pop.get(t, 0.0) for t in g])
                ),
                kind="stable",
            )
            r.append(1.0 / (int(np.flatnonzero(hit[o])[0]) + 1))
        rows.append([m, st] + r)
    return pd.DataFrame(
        rows, columns=["molecule_id", "set"] + [f"rr_{l}" for l in LAMS]
    )


def bs(x):
    x = np.asarray(x)
    return x.mean(), np.std(
        [rng.choice(x, len(x)).mean() for _ in range(2000)]
    )


R = {
    n: run(f"sub_492_{n if n != 'np2b2' else 'np2b'}", f"ans_{n}")
    for n in ("cv2a", "cv2b", "np2b2")
}
for n, d in R.items():
    print(n, " ".join(f"lam {l}: {d[f'rr_{l}'].mean():.4f}" for l in LAMS))
pick = lambda d: max(LAMS, key=lambda l: d[f"rr_{l}"].mean())
la, lb = pick(R["cv2a"]), pick(R["cv2b"])
lab = pick(pd.concat([R["cv2a"], R["cv2b"]]))
out = pd.concat(
    [
        R["cv2b"].assign(
            d=R["cv2b"][f"rr_{la}"] - R["cv2b"]["rr_0.0"], cv="cv2b"
        ),
        R["cv2a"].assign(
            d=R["cv2a"][f"rr_{lb}"] - R["cv2a"]["rr_0.0"], cv="cv2a"
        ),
        R["np2b2"].assign(
            d=R["np2b2"][f"rr_{lab}"] - R["np2b2"]["rr_0.0"], cv="np2b2"
        ),
    ]
)
out.to_parquet("oof/popx_492.parquet", index=False)
print(
    f"lam chosen: on cv2a {la} (used for cv2b), on cv2b {lb} (used for cv2a), on both {lab} (used for np2b2)"
)
print(
    f"all n{len(out)} d {bs(out.d)[0]:+.4f} se {bs(out.d)[1]:.4f} up {(out.d > 0).sum()} down {(out.d < 0).sum()} | "
    + " ".join(
        f"{s} {bs(g.d)[0]:+.4f}±{bs(g.d)[1]:.4f}"
        for s, g in out.groupby("set")
    )
)
