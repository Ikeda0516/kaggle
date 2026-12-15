#!/usr/bin/env python3
"""11-24 H-MSGPT (PLAN.md): MS-GPT inputs (the NPLIB1 benchmark layout) for np2b2 and the C3 molecules of cv2a+cv2b.
Per molecule: the supported positive-ion spectrum with the most annotated peaks; formula = the chain 0.492's rank-1 candidate's formula
('chain') or the answer's formula ('oracle', an upper bound only). smiles / inchikey = the answer (MS-GPT uses them only for its own
metrics: query_mlm.py reads pi and the formula). Out: OUT/<set>_<src>/test/part-00000.parquet."""

import os, sys
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../tools"))
import subform as S

RDLogger.DisableLog("rdApp.*")
C = "/home/yuma/kg/casmi/work/chain"
T = "/home/yuma/kg/casmi/work/cv"
OUT = "/home/yuma/kg/casmi/ext/msgpt/out/inp"


def formula(smi):
    m = Chem.MolFromSmiles(str(smi))
    return CalcMolFormula(m) if m is not None else None


def rank1(sub_csv):
    s = pd.read_csv(sub_csv)
    return {
        m: str(v).split(";")[0]
        for m, v in zip(s[s.columns[0]], s[s.columns[1]].fillna(""))
    }


def build(name, test, ans, r1):
    rows = {"chain": [], "oracle": []}
    info = []
    for mid, g in test[test.molecule_id.isin(ans.molecule_id)].groupby(
        "molecule_id"
    ):
        a = ans[ans.molecule_id == mid].iloc[0]
        m = Chem.MolFromSmiles(a.smiles)
        ik = Chem.MolToInchiKey(m) if m is not None else ""
        fs = {"chain": formula(r1.get(mid, "")), "oracle": formula(a.smiles)}
        for src, f in fs.items():
            best = None
            for r in g.itertuples():
                if r.adduct not in S.ADDUCT or not f:
                    continue
                pf = S.annotate(
                    f,
                    r.adduct,
                    list(r.ms2_mzs),
                    list(r.ms2_normalized_intensities),
                )
                if (
                    pf
                    and pf["formula"]
                    and (
                        best is None
                        or len(pf["formula"]) > len(best[1]["formula"])
                    )
                ):
                    best = (r, pf)
            if best is None:
                continue
            r, pf = best
            rows[src].append(
                dict(
                    identifier=str(mid),
                    formula=f,
                    smiles=a.smiles,
                    inchikey=ik,
                    precursor_mz=float(r.precursor_mz),
                    adduct=S.ADDUCT[r.adduct][1],
                    collision_energy=float("nan"),
                    peak_formula=pf,
                    mz=[float(x) for x in r.ms2_mzs],
                    intensity=[float(x) for x in r.ms2_normalized_intensities],
                )
            )
        info.append(
            dict(
                molecule_id=mid,
                set=a.set,
                chain_formula=fs["chain"],
                oracle_formula=fs["oracle"],
                formula_ok=fs["chain"] == fs["oracle"],
                adducts=",".join(sorted(set(g.adduct))),
            )
        )
    for src, rr in rows.items():
        d = f"{OUT}/{name}_{src}/test"
        os.makedirs(d, exist_ok=True)
        pd.DataFrame(rr).to_parquet(f"{d}/part-00000.parquet", index=False)
    inf = pd.DataFrame(info)
    inf.to_parquet(f"{OUT}/{name}_info.parquet", index=False)
    print(
        name,
        "molecules",
        len(inf),
        "| chain rows",
        len(rows["chain"]),
        "oracle rows",
        len(rows["oracle"]),
        "| chain formula = answer formula",
        int(inf.formula_ok.sum()),
        inf.groupby("set").formula_ok.mean().round(3).to_dict(),
    )


if __name__ == "__main__":
    build(
        "np2b2",
        pd.read_parquet(f"{T}/np2b2_comp/test.parquet"),
        pd.read_parquet(f"{C}/ans_np2b2.parquet"),
        rank1(f"{C}/sub_492_np2b.csv"),
    )
    tests, answers, r1 = [], [], {}
    for s in ("cv2a", "cv2b"):
        tests.append(pd.read_parquet(f"{T}/{s}_comp/test.parquet"))
        a = pd.read_parquet(f"{C}/ans_{s}.parquet")
        answers.append(a[a.set == "C3"])
        r1.update(rank1(f"{C}/sub_492_{s}.csv"))
    build(
        "c3",
        pd.concat(tests),
        pd.concat(answers).drop_duplicates("molecule_id"),
        r1,
    )
