"""11-21 H-NPFIRST (past_comp E-06): swap chain rank 1 and 2 when same formula, rank 1 not in a natural-product DB and rank 2 is. Paired
per-molecule RR difference with a molecule bootstrap SE. Registered in PLAN.md before running."""

import sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
import metric as M, c2mix as X
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
key = lru_cache(maxsize=None)(M.ik14)


@lru_cache(maxsize=None)
def info(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    return CalcMolFormula(m), Chem.MolToInchiKey(m)[:14]


KN = "--known" in sys.argv
BLK = "--block" in sys.argv
W = "/home/yuma/kg/casmi"
NP = set(pd.read_parquet(f"{W}/work/npkeys/np_keys.parquet").k)
import pyarrow.parquet as pq

TR = set(
    pq.read_table(f"{W}/data/train.parquet", columns=["inchikey14"])
    .column(0)
    .to_pylist()
)


def known(s):
    return info(s)[1] in TR or key(s) in TR


def swap_np(L):
    return (
        len(L) >= 2
        and info(L[0])[0] is not None
        and info(L[0])[0] == info(L[1])[0]
        and not isnp(L[0])
        and isnp(L[1])
    )


def swap_kn(L):
    return (
        len(L) >= 2
        and info(L[0])[0] is not None
        and info(L[0])[0] == info(L[1])[0]
        and not known(L[0])
        and known(L[1])
    )


def isnp(s):
    k = info(s)[1]
    return k in NP or key(s) in NP


rows = []
SETS = (
    (("cv1b", "cv1b", "work/cv/cvtest_cv1_answers.parquet"),)
    if "--cv1b" in sys.argv
    else (
        ("cv2a", "cv2a", "work/cv/cvtest_cv2a_answers.parquet"),
        ("cv2b", "cv2b", "work/cv/cvtest_cv2b_answers.parquet"),
        ("np2b2", "r492np2b", "work/chain/ans_np2b2.parquet"),
    )
)
for lab, run, ans in SETS:
    sub = X.read_sub(f"{W}/work/base/{run}/submission.csv")
    a = pd.read_parquet(f"{W}/{ans}")
    grp = a["set"] if "set" in a.columns else pd.Series([lab] * len(a))
    for mid, smi, g in zip(a.molecule_id, a.smiles, grp):
        L0 = sub.get(mid, [])
        k = key(smi)
        L = (
            [L0[1], L0[0]] + L0[2:] if swap_np(L0) else L0
        )  # base = chain + H-NPFIRST
        new = [L[1], L[0]] + L[2:] if KN and swap_kn(L) else L
        sw = int(new is not L)
        if BLK:
            f0 = info(L0[0])[0] if L0 else None
            pos = [
                i
                for i in range(min(5, len(L0)))
                if f0 is not None and info(L0[i])[0] == f0
            ]
            items = [L0[i] for i in pos]
            items = [x for x in items if isnp(x)] + [
                x for x in items if not isnp(x)
            ]
            new = list(L0)
            for i, x in zip(pos, items):
                new[i] = x
            sw = int(new != L0)
            rows.append(
                dict(
                    lab=lab,
                    grp=g if lab != "np2b2" else "np2b2",
                    b=X.rr(L0, k, key),
                    n=X.rr(new, k, key),
                    sw=sw,
                    np1=X.rr(L, k, key),
                )
            )
            continue
        rows.append(
            dict(
                lab=lab,
                grp=g if lab != "np2b2" else "np2b2",
                b=X.rr(L0 if not KN else L, k, key),
                n=X.rr(new if KN else L, k, key),
                sw=sw if KN else int(L is not L0),
            )
        )
d = pd.DataFrame(rows)
d["dl"] = d.n - d.b
rng = np.random.default_rng(0)


def se(x):
    x = x.values
    return np.std(
        [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    )


for name, x in [("ALL", d)] + list(d.groupby("grp")):
    s = x[x.sw == 1]
    print(
        f"{name:6s} n {len(x):4d} base {x.b.mean():.4f} new {x.n.mean():.4f} diff {x.dl.mean():+.4f} SE {se(x.dl):.4f} | swaps {len(s)} up {(s.dl > 0).sum()} down {(s.dl < 0).sum()}"
    )
