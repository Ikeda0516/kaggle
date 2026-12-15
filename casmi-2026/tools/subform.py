#!/usr/bin/env python3
"""11-24 H-MSGPT (PLAN.md): annotate MS/MS peaks with sub-formulas of a molecular formula, in the input layout MS-GPT's MIST encoder
reads (peak_formula = {formula, formula_mass_no_adduct, inten}: NEUTRAL fragment formulas; the fragment ion carries the precursor's adduct).
For each peak the sub-formula (element counts <= the molecule's) whose neutral mass + adduct shift is within tol of the m/z, the smallest
error winning; H is solved from the mass, not enumerated. Tests: tests/test_subform.py."""

import itertools, re
import numpy as np

MASS = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "P": 30.97376163,
    "S": 31.97207100,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
    "Si": 27.9769265325,
    "Na": 22.9897692809,
    "K": 38.96370668,
}
E = 0.00054857990946
# adduct -> (mass added to the neutral fragment to make the ion, the MIST ion name); positive ions only (MIST's ION_INDEX)
ADDUCT = {
    "[M+H]+": (MASS["H"] - E, "[M+H]+"),
    "[M+Na]+": (MASS["Na"] - E, "[M+Na]+"),
    "[M+K]+": (MASS["K"] - E, "[M+K]+"),
    "[M+NH4]+": (MASS["N"] + 4 * MASS["H"] - E, "[M+NH4]+"),
    "[M]+": (-E, "[M]+"),
    "[M+H-H2O]+": (MASS["H"] - E - 2 * MASS["H"] - MASS["O"], "[M+H-H2O]+"),
    "[M-H2O+H]+": (MASS["H"] - E - 2 * MASS["H"] - MASS["O"], "[M+H-H2O]+"),
}
PAT = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse(f):
    c = {}
    for el, n in PAT.findall(f):
        if el:
            c[el] = c.get(el, 0) + (int(n) if n else 1)
    return c


def fmt(c):
    order = ["C", "H"] + sorted(k for k in c if k not in ("C", "H"))
    return "".join(
        f"{k}{c[k] if c[k] != 1 else ''}" for k in order if c.get(k, 0) > 0
    )


def mass(c):
    return sum(MASS[k] * v for k, v in c.items())


def annotate(formula, adduct, mzs, ints, ppm=10.0, abs_tol=0.002):
    """-> dict(formula=[...], formula_mass_no_adduct=[...], inten=[...]) for the peaks that got a sub-formula (None if unsupported)."""
    if adduct not in ADDUCT:
        return None
    c = parse(formula)
    if not c or any(k not in MASS for k in c):
        return None
    shift = ADDUCT[adduct][0]
    heavy = [k for k in c if k != "H"]
    Hmax = c.get("H", 0)
    combos = []
    for counts in itertools.product(*[range(c[k] + 1) for k in heavy]):
        hc = dict(zip(heavy, counts))
        combos.append((hc, mass(hc)))
    out = {"formula": [], "formula_mass_no_adduct": [], "inten": []}
    for mz, it in zip(mzs, ints):
        target = float(mz) - shift
        tol = max(abs_tol, float(mz) * ppm * 1e-6)
        best = None
        for hc, hm in combos:
            h = int(round((target - hm) / MASS["H"]))
            if h < 0 or h > Hmax:
                continue
            m = hm + h * MASS["H"]
            err = abs(m - target)
            if (
                err <= tol
                and (best is None or err < best[0])
                and (hm > 0 or h > 0)
            ):
                best = (err, dict(hc, H=h), m)
        if best is not None:
            out["formula"].append(fmt(best[1]))
            out["formula_mass_no_adduct"].append(best[2])
            out["inten"].append(float(it))
    return out
