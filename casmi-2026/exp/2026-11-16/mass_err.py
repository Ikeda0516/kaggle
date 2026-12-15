"""11-16: the precursor mass error of the CV query molecules (median neutral mass over a molecule's spectra, positive mode corrected by
-0.000548 Da, as in tools/fpmodel.py) against the true monoisotopic mass: ppm quantiles per set, and how many candidates each window keeps.
Record for the choice of the candidate window (the public base uses 10 ppm). Run: tools/dock.sh run python exp/2026-11-16/mass_err.py"""

import numpy as np, pandas as pd

D = "/home/yuma/kg/casmi/work"
st = pd.read_parquet(f"{D}/structs.parquet")
sc = pd.read_parquet(f"{D}/cv/structs_C.parquet")
true = dict(zip(st.ik14c, st.mass))
true.update(dict(zip(sc.ik14c, sc.mass)))
allm = np.sort(np.concatenate([st.mass.values, sc.mass.values]))
trm = np.sort(st.mass.values)
for name in ("A", "B", "C"):
    z = np.load(f"{D}/fp/smoke/pred_{name}.npz", allow_pickle=False)
    M = z["mass"]
    T = np.array([true[k] for k in z["key"]])
    ok = np.isfinite(M)
    ppm = (M[ok] - T[ok]) / T[ok] * 1e6
    q = np.quantile(np.abs(ppm), [0.5, 0.8, 0.9, 0.95, 0.99])
    print(
        f"{name}: n {ok.sum()} (no mass {(~ok).sum()}) | signed median {np.median(ppm):+.2f} ppm, mean {ppm.mean():+.2f} | |ppm| q50 {q[0]:.2f} q80 {q[1]:.2f} q90 {q[2]:.2f} q95 {q[3]:.2f} q99 {q[4]:.2f}"
        f" | inside 3 ppm {np.mean(np.abs(ppm) <= 3):.3f}, 5 ppm {np.mean(np.abs(ppm) <= 5):.3f}, 10 ppm {np.mean(np.abs(ppm) <= 10):.3f}"
    )
    ms = allm if name == "C" else trm
    for w in (3, 5, 10):
        tol = M[ok] * w * 1e-6
        n = np.searchsorted(ms, M[ok] + tol) - np.searchsorted(ms, M[ok] - tol)
        print(
            f"   window {w} ppm: candidates median {np.median(n):.0f}, mean {n.mean():.0f}"
        )
