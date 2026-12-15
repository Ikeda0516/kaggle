"""H-S7SIM: what the chain's Stage 7 would do on real timsTOF natural-product spectra.

Stage 7 (apex-extlib in s531's cell 26) takes, per molecule, the external
reference spectrum (Source A = GNPS-full rebuild without NIST rows, Source B =
MassBank harmonized without the CASMI subset) with the highest greedy cosine
(sqrt intensities, 0.015 Da, one-to-one peaks), among references of the same
ion mode whose precursor m/z is within 10 ppm + 0.002 Da of the query's, with at
least K = 4 matched peaks and an exact mass within 15 ppm of the query's neutral
mass. cos >= 0.80 puts that structure at rank 1; 0.72 <= cos < 0.80 at rank 2.

The boxes cannot show the case "the answer is in an external library but not in
train" (they remove the answers from the external libraries). Here the queries
are the enveda-np-examples spectra (ev250: the test's instrument and pipeline),
matched against the external libraries as they are, so both cases appear:
answers present in the references (what Stage 7 can rescue) and answers absent
(what it can only get wrong).

Usage: python exp/2026-12-09/s7sim.py OUT.json [SET=ev250]
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

IN = Path("/var/tmp/casmi_base/in")
SRC_A = IN / "taeyangg4__casmi26-extlib-gnps-full"
SRC_B = IN / "samartalwar__casmi-2026-spectral-library-massbankharmonized" / "spectra.parquet"
TAU, TIER2, K_PEAKS, MAX_PPM = 0.80, 0.72, 4, 15.0
PROTON = 1.007276
ADDUCT_DELTA = {
    "[M+H]+": PROTON,
    "[M+NH4]+": 18.033823,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": PROTON - 18.010565,
    "[M-2H2O+H]+": PROTON - 2 * 18.010565,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON - 18.010565,
    "[M+CH2O2-H]-": 46.005479 - PROTON,
    "[M+Cl]-": 34.969402,
}


def greedy_cos(qm, qi, rm, ri, tol=0.015):
    """Return (cosine, matched peaks) with the chain's greedy one-to-one rule."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, "left")
    j1 = np.searchsorted(rm, qm + tol, "right")
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += p
        n += 1
    return float(s), n


def best_match(queries, prec, mode, refs, mass_of):
    """Best Stage 7 match of one molecule.

    queries: list of dicts (mz, it, prec, mode, nm); prec/mode: sorted arrays of
    the references' precursor m/z and ion mode; refs: list of (mz, it, key, smi)
    in the same order; mass_of: SMILES -> exact mass (or None).
    Returns (cos, k, key, smi) or (0, 0, None, None).
    """
    best = (0.0, 0, None, None, 0.0)
    for q in queries:
        tol = q["prec"] * 10e-6 + 0.002
        lo = np.searchsorted(prec, q["prec"] - tol, "left")
        hi = np.searchsorted(prec, q["prec"] + tol, "right")
        for r in range(lo, hi):
            if mode[r] != q["mode"]:
                continue
            mz, it, key, smi = refs[r]
            c, k = greedy_cos(q["mz"], q["it"], mz, it)
            if k >= K_PEAKS and c > best[0]:
                best = (c, k, key, smi, q["nm"])
    c, k, key, smi, nm = best
    if smi is None or c < TIER2:
        return 0.0, 0, None, None
    mw = mass_of(smi)
    if mw is not None and nm > 0 and abs(mw - nm) / nm > MAX_PPM * 1e-6:
        return 0.0, 0, None, None
    return c, k, key, smi


def classify(c, key, answer):
    """Stage 7's action and whether it is right: rank1_hit, rank1_miss, rank2_hit, rank2_miss, none."""
    if key is None or c < TIER2:
        return "none"
    tier = "rank1" if c >= TAU else "rank2"
    return f"{tier}_{'hit' if key == answer else 'miss'}"


def load_refs():
    """Sources A and B as the chain loads them, sorted by precursor m/z."""
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    rows = []
    meta = pd.read_parquet(SRC_A / "ext_meta.parquet")
    mz_all = np.load(SRC_A / "ext_mz.npy", mmap_mode="r")
    in_all = np.load(SRC_A / "ext_in.npy", mmap_mode="r")
    keep = ~meta.source_library.astype(str).str.contains("NIST", case=False, na=False)
    for idx in np.flatnonzero(keep.values):
        r = meta.iloc[idx]
        mz, it = np.asarray(mz_all[idx], float), np.asarray(in_all[idx], float)
        ok = (mz > 0) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 3:
            continue
        o = np.argsort(mz)
        mode = 1 if "pos" in str(r.ionization_mode).lower() else -1
        rows.append((float(r.precursor_mz), mode, mz[o], it[o], str(r.inchikey14), str(r.normalized_smiles), "A"))
    mb = pd.read_parquet(SRC_B, columns=["smiles", "exact_mass", "ion_mode", "mzs", "intensities", "is_casmi_subset"])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
    k14 = {}
    for r in mb.itertuples(index=False):
        mode = 1 if "pos" in str(r.ion_mode).lower() else -1
        mz, it = np.asarray(r.mzs, float), np.asarray(r.intensities, float)
        ok = (mz > 0) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 3:
            continue
        smi = str(r.smiles)
        if smi not in k14:
            m = Chem.MolFromSmiles(smi)
            k14[smi] = MolToInchiKey(m)[:14] if m is not None else ""
        o = np.argsort(mz)
        rows.append((float(r.exact_mass) + PROTON * mode, mode, mz[o], it[o], k14[smi], smi, "B"))
    rows.sort(key=lambda x: x[0])
    prec = np.array([x[0] for x in rows])
    mode = np.array([x[1] for x in rows])
    refs = [(x[2], x[3], x[4], x[5]) for x in rows]
    src = [x[6] for x in rows]
    return prec, mode, refs, src


def queries_of(test):
    """Per-molecule query spectra as the chain builds them."""
    out = {}
    for r in test.itertuples(index=False):
        m = np.asarray(r.ms2_mzs, float)
        it = np.asarray(r.ms2_normalized_intensities, float)
        p = float(r.precursor_mz)
        ad = str(getattr(r, "adduct", ""))
        mode = -1 if ad.endswith("-") else 1
        ok = (m > 0) & (it > 0) & (m <= p + 0.5)
        m, it = m[ok], it[ok]
        o = np.argsort(m)
        nm = p - ADDUCT_DELTA.get(ad, PROTON * mode)
        out.setdefault(str(r.molecule_id), []).append(dict(mz=m[o], it=it[o], prec=p, mode=mode, nm=nm))
    return out


def summarise(rows):
    """Counts of Stage 7's actions, split by whether the answer is in the references."""
    out = {}
    for present in (True, False):
        sub = [r for r in rows if r["answer_in_refs"] == present]
        c = {}
        for r in sub:
            c[r["action"]] = c.get(r["action"], 0) + 1
        out["answer_in_refs" if present else "answer_not_in_refs"] = dict(n=len(sub), **c)
    return out


def main():
    from functools import lru_cache

    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    sys.path[:0] = ["exp/2026-12-09", "exp/2026-12-08", "exp/2026-12-04", "exp/2026-12-03", "tools", "src"]
    from stagewise import answers_of

    out = sys.argv[1]
    kv = dict(a.split("=", 1) for a in sys.argv[2:])
    s = kv.get("SET", "ev250")

    @lru_cache(maxsize=None)
    def mass_of(smi):
        m = Chem.MolFromSmiles(smi)
        return ExactMolWt(m) if m is not None else None

    ans = answers_of(s)
    test = pd.read_parquet(IN / f"{s}_comp" / "test.parquet")
    q = queries_of(test)
    prec, mode, refs, src = load_refs()
    keys = {r[2] for r in refs}
    rows = []
    for mid in sorted(ans):
        c, k, key, smi = best_match(q.get(mid, []), prec, mode, refs, mass_of)
        rows.append(
            dict(
                mid=mid,
                answer=ans[mid],
                answer_in_refs=ans[mid] in keys,
                cos=round(c, 4),
                k=k,
                key=key,
                action=classify(c, key, ans[mid]),
            )
        )
    res = dict(set=s, n=len(rows), refs=len(refs), summary=summarise(rows), rows=rows)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
