#!/usr/bin/env python3
"""11-25 H-STACK-SUB (PLAN.md): the per-candidate features of the 0.505 chain's final 25 (no answers), shared by the CV study
(exp/2026-11-24/stack505.py) and the submission cell (exp/2026-11-25/stack_cell.py), so both build exactly the same numbers.
Inputs are the chain's own files in its working directory: the final submission (molecule_id, SMILES list), neural_ours.parquet,
neural_public.parquet and variants/submission_*.csv. ik14 is the official metric key (tools/metric.py).
Tests: tests/test_stackfeat.py."""

import os, glob
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
EVC = [
    "baseline_rank",
    "main_rank",
    "prefusion_rank",
    "engine2_rank",
    "pubchem_rank",
    "library_max",
    "ice",
    "gl",
    "neural_cos",
    "neural_fp",
    "neural_score",
    "neural_std",
    "neural_cos_pub",
    "neural_fp_pub",
    "neural_score_pub",
    "neural_std_pub",
    "n_spectra",
    "n_adducts",
]
RANKS = [
    "baseline_rank",
    "main_rank",
    "prefusion_rank",
    "engine2_rank",
    "pubchem_rank",
]
ZC = ["ice", "gl", "neural_score", "neural_score_pub"]


def formula(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) and len(s) < 2000 else None
    return CalcMolFormula(m) if m is not None else None


def lists(path, k=25):
    s = pd.read_csv(path)
    return {
        str(m): [t.strip() for t in str(v).split(";")[:k] if t.strip()]
        for m, v in zip(s.iloc[:, 0], s.iloc[:, 1].fillna(""))
    }


def evidence(ours, pub):
    ev = ours.merge(
        pub[
            [
                "molecule_id",
                "metric_key",
                "neural_cos",
                "neural_fp",
                "neural_score",
                "neural_std",
            ]
        ],
        on=["molecule_id", "metric_key"],
        how="left",
        suffixes=("", "_pub"),
    )
    ev["molecule_id"] = ev["molecule_id"].astype(str)
    return ev.drop_duplicates(["molecule_id", "metric_key"]).set_index(
        ["molecule_id", "metric_key"]
    )


def frame(fin, ev, var, key, mols=None):
    """fin {mid: [smiles]}, ev (evidence()), var {name: {mid: [smiles]}}, key smiles->ik14 -> one row per (molecule, candidate)"""
    vk = {
        v: {m: {key(t): i + 1 for i, t in enumerate(l)} for m, l in d.items()}
        for v, d in var.items()
    }
    rows = []
    for m in mols if mols is not None else list(fin):
        L = fin.get(m, [])
        keys = [key(t) for t in L]
        fs = [formula(t) for t in L]
        f1 = fs[0] if fs else None
        for i, (t, kk, ff) in enumerate(zip(L, keys, fs)):
            r = dict(
                mol=m,
                molecule_id=m,
                cand=t,
                cand_key=kk,
                rank=i + 1,
                log_rank=np.log(i + 1),
                top1_formula=bool(ff is not None and ff == f1),
                n_same_formula=sum(1 for x in fs if x == ff),
            )
            e = ev.loc[(m, kk)] if (m, kk) in ev.index else None
            r["in_ev"] = int(e is not None)
            for c in EVC:
                v = e[c] if e is not None and c in e.index else np.nan
                r[c] = (
                    float(v)
                    if v is not None
                    and not (isinstance(v, float) and np.isnan(v))
                    else np.nan
                )
            for v, d in vk.items():
                r[f"var_{v}"] = np.log(d.get(m, {}).get(kk, 30))
            rows.append(r)
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    for c in ZC:  # within-molecule standardised copies
        g = d.groupby("mol")[c]
        d[f"{c}_z"] = (d[c] - g.transform("mean")) / (
            g.transform("std") + 1e-9
        )
        d[f"{c}_r"] = g.rank(ascending=False)
    for c in RANKS:
        d[c] = np.log(d[c].where(d[c] > 0, 30).fillna(30))
    return d


def from_workdir(work, sub_csv, key):
    """the chain's files as the notebook leaves them in /kaggle/working"""
    ours = pd.read_parquet(os.path.join(work, "neural_ours.parquet"))
    ev = evidence(
        ours, pd.read_parquet(os.path.join(work, "neural_public.parquet"))
    )
    var = {
        os.path.basename(f)[11:-4]: lists(f)
        for f in sorted(
            glob.glob(os.path.join(work, "variants", "submission_*.csv"))
        )
    }
    return frame(lists(sub_csv), ev, var, known_keys(ours, key))


def known_keys(ours, key):
    """the chain already keyed its candidates (neural_ours smiles -> metric_key, the official key: 400/400 agree on cv2a): reuse them, key() the rest"""
    known = (
        dict(zip(ours["smiles"], ours["metric_key"]))
        if {"smiles", "metric_key"} <= set(ours.columns)
        else {}
    )
    return lambda s: known[s] if s in known else key(s)


def matrix(d, feats):
    """features in the saved order; c_na = missingness of c; columns absent here are NaN (their _na = 1)"""
    X = pd.DataFrame(index=d.index)
    for c in feats:
        if c.endswith("_na") and c[:-3] in feats:
            X[c] = (
                d[c[:-3]].isna().astype(float) if c[:-3] in d.columns else 1.0
            )
        else:
            X[c] = d[c].astype(float) if c in d.columns else np.nan
    return np.nan_to_num(X.to_numpy(np.float64), nan=0.0)
