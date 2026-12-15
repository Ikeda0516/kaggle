#!/usr/bin/env python3
"""H-ICEFT (11-20, PLAN.md): same-formula decoys from the PubChem tier (tools/pcrank.Tier) for GLACIER's contrastive fine-tuning.
ms-pred reads pubchem_formulae_inchikey.hdf5: one dataset per CalcMolFormula key, a JSON list of [smiles_nostereo, inchikey]
(research/models/20261120_mspred_finetune_spec.md). Isomers share the exact monoisotopic mass, so tier rows within 1e-5 Da of the
formula's mass are read and kept if their formula matches (at most `cap` per formula, the first ones in tier order).
  mspred_decoys.py build --labels labels.tsv --out decoys.jsonl [--tier PREFIX --cap 300 --nproc 14]
      -> one line per formula {"formula": f, "items": [[smiles, inchikey], ...]} (to hdf5 with the ms-pred environment: tojson2h5)
  mspred_decoys.py h5 --jsonl decoys.jsonl --out pubchem_formulae_inchikey.hdf5        (needs h5py)
Tests: tests/test_mspred_decoys.py."""

import argparse, json, os, re, sys
from multiprocessing import Pool
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MONO = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "S": 31.97207100,
    "P": 30.97376163,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
    "Si": 27.9769265325,
    "B": 11.0093054,
    "Se": 79.9165213,
    "Na": 22.9897692809,
}


def exact_mass(f):
    m = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        if el not in MONO:
            return None
        m += MONO[el] * (int(n) if n else 1)
    return m


def isomers(T, formula, cap=300, tol=1e-5):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    m = exact_mass(formula)
    if m is None:
        return []
    import numpy as np

    lo, hi = (int(x) for x in np.searchsorted(T.mass, [m - tol, m + tol]))
    out = []
    for i in range(lo, hi):
        mol = Chem.MolFromSmiles(T.smiles(i))
        if mol is None or CalcMolFormula(mol) != formula:
            continue
        Chem.RemoveStereochemistry(mol)
        out.append([Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)])
        if len(out) >= cap:
            break
    return out


_T = {}


def _one(f):
    import pcrank as P

    if "T" not in _T:
        _T["T"] = P.Tier(_T["prefix"])
    return f, isomers(_T["T"], f, _T["cap"])


def build(a):
    import pcrank as P

    fs = sorted(set(pd.read_csv(a.labels, sep="\t").formula.astype(str)))
    _T.update(prefix=a.tier, cap=a.cap)
    n = 0
    with Pool(a.nproc) as pool, open(a.out, "w") as fh:
        for f, items in pool.imap_unordered(_one, fs, chunksize=16):
            if items:
                fh.write(json.dumps({"formula": f, "items": items}) + "\n")
                n += 1
    print(f"mspred_decoys: {n} of {len(fs)} formulas with isomers -> {a.out}")


def to_h5(a):
    import h5py

    with h5py.File(a.out, "w") as h, open(a.jsonl) as fh:
        for line in fh:
            r = json.loads(line)
            d = h.create_dataset(
                r["formula"],
                (1,),
                dtype=h5py.string_dtype(),
                compression="gzip",
            )
            d[0] = json.dumps(r["items"])
    print("written", a.out)


def main(argv=None):
    import pcrank as P

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "h5"))
    ap.add_argument("--labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", default=P.TIER)
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--nproc", type=int, default=14)
    ap.add_argument("--jsonl")
    a = ap.parse_args(argv)
    (build if a.cmd == "build" else to_h5)(a)


if __name__ == "__main__":
    main()
