#!/usr/bin/env python3
"""Our PubChem-scale candidates inserted into the chain's 25 guesses (11-18 H-C2MIX, PLAN.md).

The public chain scores 0.000 on C2 (in PubChem, no spectra; cv1b) while our first stage over the PubChem tier + FLARE gets C 0.18-0.19
(EXP-039). Rule: our best m candidates (z(LL) + lam z(FLARE), lam = 2 as chosen on B) that are not already among the chain's guesses
(metric key) go in at rank r; the chain's guesses move down and the list is cut at 25. The chain CV's submissions are re-scored per molecule.

  c2mix.py run --flare fl_d384_e8 [--first fr10k_wide_nobce_e8 --lam 2 --work DIR]
      -> oof/c2mix_<cv>.parquet (molecule_id, set, rr_chain, rr_m<m>_r<r>) and the table of paired differences per set
Tests: tests/test_c2mix.py."""

import argparse, csv, os, sys
from functools import lru_cache
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = "/home/yuma/kg/casmi"
CVS = {
    "cv1b": (
        "work/base/cv1b/submission.csv",
        "work/cv/cvtest_cv1_answers.parquet",
    ),
    "cv2a": (
        "work/base/cv2a/submission.csv",
        "work/cv/cvtest_cv2a_answers.parquet",
    ),
    "cv2b": (
        "work/base/cv2b/submission.csv",
        "work/cv/cvtest_cv2b_answers.parquet",
    ),
}
GRID = [(m, r) for m in (1, 2, 3) for r in (2, 3, 5)]


def insert(chain, ours, m, r, key):
    have = {key(s) for s in chain}
    add = []
    for s in ours:
        k = key(s)
        if k is not None and k not in have:
            add.append(s)
            have.add(k)
        if len(add) == m:
            break
    return (chain[: r - 1] + add + chain[r - 1 :])[:25]


def zs(v):
    v = np.asarray(v, np.float64)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0.0


def our_lists(npz, s2, lam):
    out = {}
    for i, m in enumerate(npz["mol"]):
        a, b = int(npz["off"][i]), int(npz["off"][i + 1])
        if b <= a:
            continue
        f = zs(npz["score"][a:b]) + lam * zs(s2[a:b])
        o = np.argsort(-f, kind="stable")
        out[str(m).split("_", 1)[1]] = [str(npz["smiles"][a + j]) for j in o]
    return out


def rr(lst, ans, key):
    for i, s in enumerate(lst[:25]):
        if key(s) == ans:
            return 1.0 / (i + 1)
    return 0.0


def read_sub(p):
    g = {}
    csv.field_size_limit(50 << 20)
    with open(p, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            m, s = row.get("molecule_id"), row.get("smiles")
            if m not in g and isinstance(s, str):
                g[m] = [
                    t.strip()
                    for t in s.split(";")[:25]
                    if t.strip() and len(t.strip()) < 2000
                ]
    return g


def run(a):
    import metric as M, cv2 as V

    key = lru_cache(maxsize=None)(M.ik14)
    fpd = f"{a.work}/fp/{a.first}"
    ours = {}
    for s in ("A", "C"):
        z = np.load(f"{fpd}/gen1_{s}_PC.npz", allow_pickle=False)
        ours.update(
            our_lists(z, np.load(f"{fpd}/flare_{a.flare}_{s}_PC.npy"), a.lam)
        )
    allrows = []
    for cv, (sp, ap_) in CVS.items():
        ans = pd.read_parquet(f"{W}/{ap_}")
        g = read_sub(f"{W}/{sp}")
        rows = []
        for mid, st, k14, smi in zip(
            ans.molecule_id,
            ans.set.astype(str),
            ans.ik14c.astype(str),
            ans.smiles,
        ):
            k = key(smi)
            ch = g.get(mid, [])
            o = ours.get(k14, [])
            rows.append(
                [mid, st, len(o) > 0, rr(ch, k, key)]
                + [rr(insert(ch, o, m, r, key), k, key) for m, r in GRID]
            )
        df = pd.DataFrame(
            rows,
            columns=["molecule_id", "set", "has_ours", "rr_chain"]
            + [f"rr_m{m}_r{r}" for m, r in GRID],
        )
        df.to_parquet(f"oof/c2mix_{a.flare}_{cv}.parquet", index=False)
        df["cv"] = cv
        allrows.append(df)
    d = pd.concat(allrows)
    d["grp"] = d.cv.str[:3] + ":" + d.set
    print(
        f"H-C2MIX flare {a.flare}: chain and paired differences (SE) per group"
    )
    for grp, x in d.groupby("grp"):
        line = f"{grp:9s} n {len(x):3d} chain {x.rr_chain.mean():.4f} ours-available {x.has_ours.mean():.2f} |"
        for m, r in GRID:
            p = V.paired(
                x[f"rr_m{m}_r{r}"].reset_index(drop=True),
                x.rr_chain.reset_index(drop=True),
                tau=0.005,
                w=1.0,
            )
            line += f" m{m}r{r} {p['d']:+.4f}({p['se']:.4f})"
        print(line, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run",))
    ap.add_argument("--flare", default="fl_d384_e8")
    ap.add_argument("--first", default="fr10k_wide_nobce_e8")
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--work", default=f"{W}/work_p10k")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
