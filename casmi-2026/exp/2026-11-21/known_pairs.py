"""11-21 E-05 groundwork: isomer pairs (chain rank 1/2, same formula, answer among them) by whether each candidate has train spectra."""

import sys, collections, pandas as pd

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
import pyarrow.parquet as pq

TR = set(
    pq.read_table(f"{W}/data/train.parquet", columns=["inchikey14"])
    .column(0)
    .to_pylist()
)


def known(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return False
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14] in TR or key(s) in TR


for lab, run, ans in (
    ("cv1b", "cv1b", "work/cv/cvtest_cv1_answers.parquet"),
    ("cv2a", "cv2a", "work/cv/cvtest_cv2a_answers.parquet"),
    ("cv2b", "cv2b", "work/cv/cvtest_cv2b_answers.parquet"),
    ("np2b2", "r492np2b", "work/chain/ans_np2b2.parquet"),
):
    sub = X.read_sub(f"{W}/work/base/{run}/submission.csv")
    a = pd.read_parquet(f"{W}/{ans}")
    c = collections.Counter()
    for mid, smi in zip(a.molecule_id, a.smiles):
        L = sub.get(mid, [])
        if len(L) < 2 or form(L[0]) != form(L[1]):
            continue
        k = key(smi)
        if k not in (key(L[0]), key(L[1])):
            continue
        c[(known(L[0]), known(L[1]), 1 if k == key(L[0]) else 2)] += 1
    print(
        lab,
        " ".join(
            f"r1{'K' if a1 else 'u'}r2{'K' if a2 else 'u'}:ans@1={c[(a1, a2, 1)]},ans@2={c[(a1, a2, 2)]}"
            for a1 in (True, False)
            for a2 in (True, False)
        ),
    )
