#!/usr/bin/env python3
"""11-28 (PLAN.md EXP-121, Trust CV v4 +0.0060): drop from the chain's final lists the candidates that its post-processing cells added after
scoring (absent from neural_ours.parquet; in the 0.505 chain these are the P5 tail's generated candidates on ranks 3-25) and refill each
list with the chain's scored candidates: the remaining ones in their chain order, then the scored candidates outside the list in the
neural_ours order (= tools/contrast.py drop mode at lam 0, "drop0"). Molecules without scored candidates are left as they are.
Tests: tests/test_p5drop.py"""

import numpy as np, pandas as pd


def apply(sub, ours, k=25):
    sub = sub.copy()
    sub["molecule_id"] = sub.molecule_id.astype(str)
    o = ours[["molecule_id", "smiles"]].copy()
    o["molecule_id"] = o.molecule_id.astype(str)
    o = o.drop_duplicates(["molecule_id", "smiles"])
    scored = {
        m: g.smiles.tolist() for m, g in o.groupby("molecule_id", sort=False)
    }
    out = []
    for m, v in zip(sub.molecule_id, sub.smiles.fillna("")):
        L = [x.strip() for x in str(v).split(";") if x.strip()]
        S = scored.get(m)
        if not S:
            out.append(v)
            continue
        ss = set(S)
        keep = [x for x in L[:k] if x in ss]
        used = set(keep)
        new = keep + [x for x in S if x not in used]
        out.append(";".join(new[:k]) if new else v)
    sub["smiles"] = out
    return sub


def apply_gated(sub, ours, tau=0.5, k=25):
    """11-28 H-P5GATE: p5drop only for molecules whose scored candidates include a library match (max library_max >= tau); the others keep
    the chain's list (the generated candidates are the only hope for a structure that no library knows)"""
    o = ours.copy()
    o["molecule_id"] = o.molecule_id.astype(str)
    lib = o.groupby("molecule_id").library_max.max()
    strong = set(lib[lib >= tau].index)
    sub = sub.copy()
    sub["molecule_id"] = sub.molecule_id.astype(str)
    d = apply(sub, ours, k)
    sub["smiles"] = [
        n if m in strong else v
        for m, v, n in zip(sub.molecule_id, sub.smiles, d.smiles)
    ]
    return sub


def _lists(sub):
    return {
        str(m): [x.strip() for x in str(v).split(";") if x.strip()]
        for m, v in zip(sub.molecule_id, sub.smiles.fillna(""))
    }


def vt_inserts(final, before, ours):
    """11-29 H-VTKEEP: per molecule, the late candidates (not in neural_ours) of the final list that the list before the virtual-NP step
    did not hold = the virtual-NP inserts"""
    sc = {}
    for m, s in zip(ours.molecule_id.astype(str), ours.smiles):
        sc.setdefault(m, set()).add(s)
    b = _lists(before)
    out = {}
    for m, L in _lists(final).items():
        v = {
            x
            for x in L
            if x not in sc.get(m, set()) and x not in set(b.get(m, []))
        }
        if v:
            out[m] = v
    return out


def apply_keep(sub, ours, keep, k=25):
    """11-29 H-VTKEEP: drop the late candidates except keep[molecule] (kept in their order), refill from the scored candidates as apply()"""
    sub = sub.copy()
    sub["molecule_id"] = sub.molecule_id.astype(str)
    o = ours[["molecule_id", "smiles"]].copy()
    o["molecule_id"] = o.molecule_id.astype(str)
    o = o.drop_duplicates(["molecule_id", "smiles"])
    scored = {
        m: g.smiles.tolist() for m, g in o.groupby("molecule_id", sort=False)
    }
    out = []
    for m, v in zip(sub.molecule_id, sub.smiles.fillna("")):
        L = [x.strip() for x in str(v).split(";") if x.strip()]
        S = scored.get(m)
        if not S:
            out.append(v)
            continue
        ss, kp = set(S), keep.get(m, set())
        kept = [x for x in L[:k] if x in ss or x in kp]
        used = set(kept)
        new = kept + [x for x in S if x not in used]
        out.append(";".join(new[:k]) if new else v)
    sub["smiles"] = out
    return sub
