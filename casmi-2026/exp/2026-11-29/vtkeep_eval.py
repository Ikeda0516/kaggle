#!/usr/bin/env python3
"""11-29 H-VTKEEP (PLAN.md): kmax1 (the 0.510/0.511 public family) with only the P5 inserts dropped (virtual-NP inserts kept), on every
CV set with the 0.509-family multi-arm run (kmax0 = the list before the virtual-NP step) and the 0.505 run; Trust CV v4 vs the 0.505 chain,
vs k1p5 (all late inserts dropped) and vs kmax1 itself.   usage: vtkeep_eval.py   -> oof/vtkeep.parquet and VT lines"""

import glob, os, re, sys
import numpy as np, pandas as pd

R = os.environ.get("CASMI_REPO", "/mnt/c/Users/xlq/large/kg/casmi")
sys.path[:0] = [f"{R}/tools", f"{R}/exp/2026-11-28"]
import p5drop as P, ct_eval as CE, auto_report as AR

rows = []
for fa in sorted(glob.glob(f"{R}/oof/armsp5_ma509_*.parquet")):
    S = re.sub(r"^armsp5_ma509_|\.parquet$", "", os.path.basename(fa))
    fb = f"{R}/oof/armsp5_ma5_{S}.parquet"
    f1, f0 = (
        f"{CE.C}/ma/sub_ma509_kmax1_{S}.csv",
        f"{CE.C}/ma/sub_ma509_kmax0_{S}.csv",
    )
    ev = f"{CE.C}/ev/wma509_{S}/neural_ours.parquet"
    if not all(os.path.exists(x) for x in (fb, f1, f0, ev)):
        print("skip", S)
        continue
    ss = S.replace("lf3", "")
    A = "np2b2" if ss.startswith("np2b2") else ss
    ours = pd.read_parquet(ev, columns=["molecule_id", "smiles", "metric_key"])
    CE._K.update(
        {
            a: b
            for a, b in zip(ours.smiles, ours.metric_key)
            if isinstance(b, str) and len(b) == 14
        }
    )
    rd = lambda f: (
        lambda s: s.assign(
            molecule_id=s.iloc[:, 0].astype(str), smiles=s.iloc[:, 1]
        )[["molecule_id", "smiles"]]
    )(pd.read_csv(f))
    k1, k0 = rd(f1), rd(f0)
    sc = set(zip(ours.molecule_id.astype(str), ours.smiles))
    L1 = P._lists(k1)
    L0 = P._lists(k0)
    keep = {}
    for (
        m,
        L,
    ) in (
        L1.items()
    ):  # 11-29 correction: the late candidates the VT step promoted
        p0 = {x: i for i, x in enumerate(L0.get(m, []))}
        up = {
            x
            for i, x in enumerate(L)
            if (m, x) not in sc and x in p0 and i < p0[x]
        }
        if up:
            keep[m] = up
    a = pd.read_parquet(f"{CE.C}/ans_{A}.parquet")
    ans = dict(zip(a.molecule_id.astype(str), a.ik14c))
    vt = CE.rr(P.apply_keep(k1, ours, keep), ans)
    t = pd.read_parquet(fa)[
        ["molecule_id", "cv", "set", "rr_kmax1", "rr_kmax1_p5"]
    ].merge(pd.read_parquet(fb)[["molecule_id", "rr_base"]], on="molecule_id")
    t["rr_vt"] = t.molecule_id.map(vt).fillna(0.0)
    rows.append(t)
    print(
        f"VT {S:8s} n {len(t)} vt-inserted molecules {len(keep)} | 0.505 {t.rr_base.mean():.4f} kmax1 {t.rr_kmax1.mean():.4f} k1p5 {t.rr_kmax1_p5.mean():.4f} keepVT {t.rr_vt.mean():.4f}",
        flush=True,
    )
T = pd.concat(rows, ignore_index=True)
T.to_parquet(f"{R}/oof/vtkeep.parquet", index=False)
rng = np.random.default_rng(0)
g = T["set"].to_numpy()
for name, a_, b_ in (
    ("keepVT - 0.505", "rr_vt", "rr_base"),
    ("keepVT - k1p5", "rr_vt", "rr_kmax1_p5"),
    ("keepVT - 0.511", "rr_vt", "rr_kmax1"),
    ("k1p5 - 0.505", "rr_kmax1_p5", "rr_base"),
):
    m, se, parts = AR.v4((T[a_] - T[b_]).to_numpy(), g, rng)
    print(f"VT v4 {name:16s} {m:+.4f} se {se:.4f} | {parts}")
