#!/usr/bin/env python3
"""11-25 E-32+ (PLAN.md): clean np3 after exp/2026-11-25/build_np3.py. The public libraries hold spectra the hidden test cannot contain
(the test is timsTOF, 10 adducts, monoisotopic mass 157-1159 Da), and the 0.505 chain stops on them (r505n_np3: "Engine 2 did not cover
all active molecules", 10 of 500 molecules: precursor -0.0005, a negative adduct in a positive file, precursor = a dimer, mass > 1159).
Kept: a spectrum whose precursor is > 0, whose adduct is one of the 10 with the sign of its ionization mode, and whose neutral mass
(tools/libsearch.neutral_mass) is within TOL Da of the structure's exact mass; then molecules with >= 1 spectrum and mass in 157-1159.
The raw files are kept beside the answers (ans_np3_raw.parquet, np3_test_raw.parquet). Tests: tests/test_clean_np3.py.
usage: python exp/2026-11-25/clean_np3.py COMP_DIR ANS_PARQUET"""

import os, sys
import numpy as np, pandas as pd

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"
    ),
)
import libsearch as LS

TEST_ADDUCTS = {
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
}
TOL = 0.02
MLO, MHI = 157.0, 1159.0


def ok_mass(m):
    return bool(np.isfinite(m) and MLO <= m <= MHI)


def ok_spectrum(prec, adduct, mode, M):
    if not (np.isfinite(prec) and prec > 0) or adduct not in TEST_ADDUCTS:
        return False
    if adduct.endswith("+") != str(mode).lower().startswith("pos"):
        return False
    return bool(abs(LS.neutral_mass(prec, adduct) - M) <= TOL)


def clean(te, ans, mass):
    """te: test rows, ans: molecule_id per answer, mass: molecule_id -> exact mass -> (te kept, ans kept)"""
    mid = te.molecule_id.astype(str)
    keep = np.array(
        [
            ok_mass(mass.get(m, np.nan))
            and ok_spectrum(float(p), a, md, mass[m])
            for m, p, a, md in zip(
                mid, te.precursor_mz, te.adduct, te.ionization_mode
            )
        ],
        bool,
    )
    t2 = te[keep].reset_index(drop=True)
    left = set(t2.molecule_id.astype(str))
    return t2, ans[ans.molecule_id.astype(str).isin(left)].reset_index(
        drop=True
    )


def main(comp, ans_path):
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    d = os.path.dirname(ans_path)
    raw_t = os.path.join(d, "np3_test_raw.parquet")
    raw_a = os.path.join(d, "ans_np3_raw.parquet")
    if not os.path.exists(raw_t):  # first run: keep the raw files once
        pq.write_table(
            pq.read_table(os.path.join(comp, "test.parquet")), raw_t
        )
        pd.read_parquet(ans_path).to_parquet(raw_a, index=False)
    tab = pq.read_table(raw_t)
    te = tab.to_pandas()
    ans = pd.read_parquet(raw_a)
    mass = {}
    for m, s in zip(ans.molecule_id.astype(str), ans.smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        mass[m] = (
            ExactMolWt(mol)
            if mol is not None and Chem.GetFormalCharge(mol) == 0
            else np.nan
        )
    t2, a2 = clean(te, ans, mass)
    keep = te.spectrum_id.isin(set(t2.spectrum_id)).to_numpy()
    pq.write_table(tab.filter(keep), os.path.join(comp, "test.parquet"))
    ids = sorted(a2.molecule_id.astype(str))
    pd.DataFrame(
        {"molecule_id": ids, "smiles": [";".join(["CCO"] * 25)] * len(ids)}
    ).to_csv(os.path.join(comp, "sample_submission.csv"), index=False)
    a2.to_parquet(ans_path, index=False)
    print(
        f"np3 clean: spectra {len(te)} -> {len(t2)}, molecules {len(ans)} -> {len(a2)};",
        a2.set.value_counts().to_dict() if "set" in a2 else "",
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
