#!/usr/bin/env python3
"""11-28 H-COMBO (PLAN.md): each arm of a multi-arm run (base, c, cx1, cx2, ...) alone and with tools/p5drop.py on top, scored per molecule.
Inputs: work/chain/ma/sub_<TAG>_<arm>_<SET>.csv, the run's evidence work/chain/ev/w<TAG>_<SET>/neural_ours.parquet, answers ans_<set>.parquet.
usage: arms_p5.py TAG SET[,SET...] [ARMS]   -> oof/armsp5_<TAG>.parquet (molecule_id, cv, set, rr_<arm>, rr_<arm>_p5); judge with exp/2026-11-28/tcv4.py"""

import glob, os, sys
import pandas as pd

R = os.environ.get("CASMI_REPO", "/mnt/c/Users/xlq/large/kg/casmi")
sys.path[:0] = [f"{R}/tools", f"{R}/exp/2026-11-28"]
import p5drop as P, ct_eval as CE

tag = sys.argv[1]
sets = sys.argv[2].split(",")
rows = []
for S in sets:
    ss = S.replace("lf3", "")
    A = "np2b2" if ss.startswith("np2b2") else ss
    arms = (
        sys.argv[3].split(",")
        if len(sys.argv) > 3
        else sorted(
            os.path.basename(f)[len(f"sub_{tag}_") : -len(f"_{S}.csv")]
            for f in glob.glob(f"{CE.C}/ma/sub_{tag}_*_{S}.csv")
        )
    )
    ours = pd.read_parquet(
        f"{CE.C}/ev/w{tag}_{S}/neural_ours.parquet",
        columns=["molecule_id", "smiles", "metric_key", "library_max"],
    )
    CE._K.update(
        {
            a: b
            for a, b in zip(ours.smiles, ours.metric_key)
            if isinstance(b, str) and len(b) == 14
        }
    )
    a = pd.read_parquet(f"{CE.C}/ans_{A}.parquet")
    a["molecule_id"] = a.molecule_id.astype(str)
    ans = dict(zip(a.molecule_id, a.ik14c))
    grp = dict(zip(a.molecule_id, a.set))
    t = {}
    for arm in arms:
        sub = pd.read_csv(f"{CE.C}/ma/sub_{tag}_{arm}_{S}.csv")
        sub.columns = ["molecule_id", "smiles"] + list(sub.columns[2:])
        sub["molecule_id"] = sub.molecule_id.astype(str)
        sub = sub[["molecule_id", "smiles"]]
        t[f"rr_{arm}"] = CE.rr(sub, ans)
        t[f"rr_{arm}_p5"] = CE.rr(P.apply(sub, ours), ans)
        t[f"rr_{arm}_p5g"] = CE.rr(
            P.apply_gated(sub, ours, tau=0.5), ans
        )  # 11-28 H-P5GATE
    T = pd.DataFrame(t).fillna(0.0)
    T["molecule_id"] = T.index
    T["set"] = T.molecule_id.map(grp)
    T["cv"] = S
    rows.append(T.reset_index(drop=True))
    rows[-1].to_parquet(
        f"{R}/oof/armsp5_{tag}_{S}.parquet", index=False
    )  # 11-28: one file per set (exp/2026-11-28/auto_report.py)
    print(S, {k: round(v.mean(), 4) for k, v in t.items()}, flush=True)
pd.concat(rows, ignore_index=True).to_parquet(
    f"{R}/oof/armsp5_{tag}.parquet", index=False
)
