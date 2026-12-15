#!/usr/bin/env python3
"""11-25 H-STACK-SUB (PLAN.md, EXP-082): apply the saved stacker (exp/2026-11-25/stack_train.py JSON) to a submission, numpy only.
Scores: each net = Linear -> exact GELU -> Linear on (X - mu) / sd; per molecule each net's scores are z-scored, then averaged over nets.
Order (formula mode, tools/stack.py order): only the candidates sharing rank 1's formula move, inside the slots they already hold.
A molecule whose list does not start with the frame's candidates is left as it was. Tests: tests/test_stackapply.py."""

import math
import numpy as np, pandas as pd

_erf = np.vectorize(math.erf)


def net_scores(W, X):
    Z = (X - np.asarray(W["mu"])) / np.asarray(W["sd"])
    out = []
    for n in W["nets"]:
        h = Z @ np.asarray(n["w1"]).T + np.asarray(n["b1"])
        h = 0.5 * h * (1.0 + _erf(h / math.sqrt(2.0)))
        out.append((h @ np.asarray(n["w2"]).T + np.asarray(n["b2"])).ravel())
    return out


def scores(W, d, X):
    mol = d["mol"].astype(str).to_numpy()
    tot = np.zeros(len(d))
    for s in net_scores(W, X):
        x = pd.Series(s)
        g = x.groupby(mol)
        tot += (
            (x - g.transform("mean")) / (g.transform("std").fillna(0) + 1e-9)
        ).to_numpy()
    return tot / len(W["nets"])


def apply(sub, d, W, X=None, keep=None):
    """sub: molecule_id, smiles ('a;b;...'); d: tools/stackfeat.frame rows (mol, rank, top1_formula, cand) -> new sub.
    keep: molecule ids left exactly as they are (11-27 H-STACK-NOVEL: rank 1 is a train structure)"""
    X = d[W["feats"]].to_numpy(np.float64) if X is None else X
    d = d.assign(_s=scores(W, d, X))
    new = {}
    for m, g in d.groupby("mol", sort=False):
        g = g.sort_values("rank")
        cand = g["cand"].tolist()
        sc = g["_s"].to_numpy()
        blk = [i for i, t in enumerate(g["top1_formula"]) if bool(t)]
        o = list(range(len(cand)))
        for p, i in zip(blk, sorted(blk, key=lambda i: -sc[i])):
            o[p] = i
        new[str(m)] = (cand, [cand[i] for i in o])
    out = []
    for mid, s in zip(
        sub["molecule_id"].astype(str), sub["smiles"].fillna("")
    ):
        L = [t.strip() for t in str(s).split(";") if t.strip()]
        if (
            mid in new
            and (not keep or mid not in keep)
            and L[: len(new[mid][0])] == new[mid][0]
        ):
            L = new[mid][1] + L[len(new[mid][0]) :]
        out.append(";".join(L))
    return sub.assign(smiles=out)
