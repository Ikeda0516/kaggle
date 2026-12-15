#!/usr/bin/env python3
"""H-NPBLOCK (11-21, EXP-071; past_comp E-06): in each list, among the first 5 positions, the candidates whose formula equals rank 1's are
re-ordered so those whose plain InChIKey-14 (stereo removed) is in the natural-product key set come first (order kept inside each group);
other positions are untouched. Keys: the private dataset ikeda0516/casmi-np-keys (np_keys.parquet, column k).
Tests: tests/test_npblock.py."""

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
_INFO = {}


def _info(s):
    if s not in _INFO:
        f = k = None
        try:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                Chem.RemoveStereochemistry(m)
                f = CalcMolFormula(m)
                k = Chem.MolToInchiKey(m)[:14]
        except Exception:
            pass
        _INFO[s] = (f, k)
    return _INFO[s]


def reorder(L, np_keys, depth=5, np_first=True):
    if len(L) < 2:
        return list(L)
    f0 = _info(L[0])[0]
    if f0 is None:
        return list(L)
    pos = [i for i in range(min(depth, len(L))) if _info(L[i])[0] == f0]
    items = [L[i] for i in pos]
    a = [x for x in items if _info(x)[1] in np_keys]
    b = [x for x in items if _info(x)[1] not in np_keys]
    items = a + b if np_first else b + a
    out = list(L)
    for i, x in zip(pos, items):
        out[i] = x
    return out


def apply(sub, np_keys, np_first=True):
    out = sub.copy()
    out["smiles"] = [
        ";".join(reorder(str(s).split(";"), np_keys, np_first=np_first))
        for s in sub.smiles
    ]
    return out
