"""11-20 H-ICEFT: GLACIER isomer-pair accuracy (chain rank 1 vs 2, same formula, answer among them) for several score files."""

import sys, json, pandas as pd

sys.path.insert(0, "tools")
import metric as M, c2mix as X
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
tags = sys.argv[1:]
for lab, run, ans in (
    ("cv2a", "cv2a", "work/cv/cvtest_cv2a_answers.parquet"),
    ("cv2b", "cv2b", "work/cv/cvtest_cv2b_answers.parquet"),
    ("np2b", "r492np2b", "work/chain/ans_np2b2.parquet"),
):
    sub = X.read_sub(f"{W}/work/base/{run}/submission.csv")
    a = pd.read_parquet(f"{W}/{ans}")
    files = {"chain": f"{W}/work/base/{run}/icegl/gl_out.json"} | {
        t: f"{W}/work/glacier_eval/out_{lab}_{t}.json" for t in tags
    }
    raw = {t: json.load(open(f)) for t, f in files.items()}
    sc = {
        t: {} for t in files
    }  # keys only for the molecules that form a pair (fast)
    res = {t: [0, 0] for t in files}
    for mid, smi in zip(a.molecule_id, a.smiles):
        g = sub.get(mid, [])
        if len(g) < 2 or form(g[0]) != form(g[1]):
            continue
        k = key(smi)
        k1, k2 = key(g[0]), key(g[1])
        if k not in (k1, k2):
            continue
        for t in files:
            if mid not in sc[t]:
                sc[t][mid] = {
                    key(s): v
                    for s, v in raw[t].get(mid, {}).items()
                    if v is not None
                }
        if not all(k1 in sc[t][mid] and k2 in sc[t][mid] for t in files):
            continue
        for t in files:
            d = sc[t][mid]
            res[t][1] += 1
            res[t][0] += (d[k1] > d[k2]) == (k == k1)
    print(
        lab,
        " | ".join(
            f"{t} {r[0]}/{r[1]} ({r[0] / max(r[1], 1):.2f})"
            for t, r in res.items()
        ),
    )
