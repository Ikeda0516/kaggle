#!/usr/bin/env python3
"""Post-processing of a submission's candidate lists (11-16, H-POST1 in PLAN.md). Pure functions with RDKit only, so the same code can be
the last cell of the submission notebook.
  molecule_masses(test)            test rows (molecule_id, adduct, precursor_mz) -> {molecule_id: median neutral mass (nan if no known adduct)}
  window_first(cands, M, b, W)     the candidates whose mass is within |ppm - b| <= W of M first, the others after; each part keeps its order
  apply(sub, masses, b, W)         a submission frame (molecule_id, smiles "a;b;c") -> the same with every list reordered
The window (b, W) is fitted on train's timsTOF molecules (oof/tims_window.json: +0.57 ppm, 2.69 ppm), never on the queries.
Tests: tests/test_postrank.py."""

import numpy as np

PROTON = 1.007276
ADDUCTS = {
    "[M+H]+": PROTON,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": PROTON - 18.010565,
    "[M-2H2O+H]+": PROTON - 36.021129,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON - 18.010565,
    "[M+CH2O2-H]-": 46.005479 - PROTON,
    "[M+Cl]-": 34.969402,
}  # tools/libsearch.ADDUCTS (the test's 10)
_MASS = {}


def molecule_masses(test):
    out = {}
    for m, g in test.groupby("molecule_id", sort=False):
        v = [
            p - ADDUCTS[a]
            for a, p in zip(g.adduct, g.precursor_mz)
            if a in ADDUCTS
        ]
        out[m] = float(np.median(v)) if v else float("nan")
    return out


def mass_of(smiles):
    if smiles not in _MASS:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.Descriptors import ExactMolWt

        RDLogger.DisableLog("rdApp.*")
        try:
            m = Chem.MolFromSmiles(smiles)
            _MASS[smiles] = (
                float(ExactMolWt(m)) if m is not None else float("nan")
            )
        except Exception:
            _MASS[smiles] = float("nan")
    return _MASS[smiles]


def window_first(cands, M, b, W):
    if not cands or not np.isfinite(M):
        return list(cands)
    ins = [
        np.isfinite(mass_of(s)) and abs((mass_of(s) - M) / M * 1e6 - b) <= W
        for s in cands
    ]
    return [s for s, i in zip(cands, ins) if i] + [
        s for s, i in zip(cands, ins) if not i
    ]


def apply(sub, masses, b, W):
    out = sub[["molecule_id", "smiles"]].copy()
    out["smiles"] = [
        ";".join(
            window_first(
                [x for x in str(s).split(";") if x],
                masses.get(m, float("nan")),
                b,
                W,
            )
        )
        for m, s in zip(out.molecule_id, out.smiles)
    ]
    return out
