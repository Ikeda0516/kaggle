"""11-16 H-AGG (PLAN.md): how a molecule's spectra are combined, from the saved per-spectrum logits (work/fp/<tag>/spec_*.npz of
tools/fprank.py). Writes pred_{A,B,C}.npz of new tags <tag>__ml (mean logit, score f.z), <tag>__mlc (mean logit clipped at +-9.2),
<tag>__mx (the best spectrum per candidate) for tools/cv2.py eval. Run: tools/dock.sh run python exp/2026-11-16/agg_v2.py TAG"""

import os, sys, numpy as np

D = "/home/yuma/kg/casmi/work/fp"
tag = sys.argv[1]
for name in ("A", "B", "C"):
    s = np.load(f"{D}/{tag}/spec_{name}.npz", allow_pickle=False)
    p = np.load(f"{D}/{tag}/pred_{name}.npz", allow_pickle=False)
    L = s["logit"].astype(np.float32)
    ok = s["ok"]
    mol = s["mol"]
    mols = p["mol"]
    nmax = max((mol == m).sum() for m in mols[:50]) if len(mols) else 1
    nmax = int(max(np.unique(mol, return_counts=True)[1]))
    ml = np.zeros((len(mols), L.shape[1]), np.float32)
    mx = np.full((len(mols), nmax, L.shape[1]), np.nan, np.float16)
    for i, m in enumerate(mols):
        sel = (mol == m) & ok
        if sel.any():
            ml[i] = L[sel].mean(0)
            mx[i, : sel.sum()] = L[sel]
        else:
            mx[i, 0] = 0
    base = dict(mol=p["mol"], key=p["key"], mass=p["mass"], prob=p["prob"])
    for suf, lg in (("ml", ml), ("mlc", np.clip(ml, -9.2, 9.2)), ("mx", mx)):
        os.makedirs(f"{D}/{tag}__{suf}", exist_ok=True)
        np.savez(f"{D}/{tag}__{suf}/pred_{name}.npz", logit=lg, **base)
print("written", tag)
