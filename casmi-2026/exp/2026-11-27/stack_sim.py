#!/usr/bin/env python3
"""11-27 H-STACK 仮説 (d) (PLAN.md): the saved H-STACK weights (the pushed stack505_w.json) applied to the chain 0.505's CV evidence
with simulated rerun failures: ICEBERG / GLACIER scores missing for the last fraction of molecules (their budget ran out on a slower
machine), the engine-2 or PubChem subprocess failing (rank 0 everywhere). Reports chain vs stacked MRR per set, so we see whether such a
failure turns +0.015 into a large loss. usage: stack_sim.py [SETS...]"""

import json, os, sys, glob
import numpy as np, pandas as pd

sys.path.insert(0, "/mnt/c/Users/xlq/large/kg/casmi/tools")
import stackfeat as F, stackapply as A, cvtest as T, metric as M

C = "/home/yuma/kg/casmi/work/chain"
EV = f"{C}/ev"
OUT = os.environ.get("SIM_OUT", "/tmp")
W = json.load(
    open(
        "/home/yuma/kg/casmi/casmi_base/in/ikeda0516__casmi-stack505-w/stack505_w.json"
    )
)


def run(cv, ours, pub, sub_path, var, ans, tag):
    ev = F.evidence(ours, pub)
    key = F.known_keys(ours, M.ik14)
    d = F.frame(F.lists(sub_path), ev, var, key)
    X = F.matrix(d, W["feats"])
    sub = pd.read_csv(sub_path)
    sub.columns = ["molecule_id", "smiles"] + list(sub.columns[2:])
    new = A.apply(sub[["molecule_id", "smiles"]], d, W, X)
    p = f"{OUT}/sim_{cv}_{tag}.csv"
    new.to_csv(p, index=False)
    s = T.score(p, ans)
    return s


SC = {"base": lambda o, mids: o}


def drop(cols, frac):
    def f(o, mids):
        o = o.copy()
        last = set(mids[int(len(mids) * (1 - frac)) :])
        o.loc[o.molecule_id.astype(str).isin(last), cols] = np.nan
        return o

    return f


def zero(col):
    def f(o, mids):
        o = o.copy()
        o[col] = 0
        return o

    return f


SC.update(
    {
        "ice_last50": drop(["ice"], 0.5),
        "ice_all": drop(["ice"], 1.0),
        "gl_last50": drop(["gl"], 0.5),
        "gl_all": drop(["gl"], 1.0),
        "icegl_all": drop(["ice", "gl"], 1.0),
        "eng2_fail": zero("engine2_rank"),
        "pubchem_fail": zero("pubchem_rank"),
    }
)
for cv in sys.argv[1:] or ["np3", "np2b2f", "cv2b", "cv2a"]:
    w = f"{EV}/w505_{cv}"
    ours = pd.read_parquet(f"{w}/neural_ours.parquet")
    pub = pd.read_parquet(f"{w}/neural_public.parquet")
    var = {
        os.path.basename(f)[11:-4]: F.lists(f)
        for f in sorted(glob.glob(f"{EV}/var_505_{cv}/submission_*.csv"))
    }
    sub_path = f"{C}/sub_505_{cv}.csv"
    ans = pd.read_parquet(
        f"{C}/ans_{'np2b2' if cv.startswith('np2b2') else cv}.parquet"
    )
    mids = list(F.lists(sub_path))
    chain = T.score(sub_path, ans)
    for tag, fn in SC.items():
        s = run(cv, fn(ours, mids), pub, sub_path, var, ans, tag)
        x = s.merge(chain, on=["molecule_id", "set"], suffixes=("", "_c"))
        dd = x.rr - x.rr_c
        print(
            f"{cv:7s} {tag:13s} chain {x.rr_c.mean():.4f} stack {x.rr.mean():.4f} d {dd.mean():+.4f} up {(dd > 0).sum()} dn {(dd < 0).sum()} top1chg {(x.rr.eq(1) != x.rr_c.eq(1)).sum()}",
            flush=True,
        )
