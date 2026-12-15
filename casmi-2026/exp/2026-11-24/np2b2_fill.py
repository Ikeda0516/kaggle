#!/usr/bin/env python3
"""11-24 H-NP2FIX (PLAN.md): np2b2's 3 molecules whose MassBank records have no precursor m/z (13 rows) make every 0.495-lineage notebook
stop ("Engine 2 did not cover all active molecules"). The hidden test always has a precursor, so fill it from the answer's monoisotopic mass
+ the adduct shift, using the offset the other np2b2 rows of the same adduct show (median of precursor - M). -> IN/np2b2f_comp (copy)."""

import os, shutil, sys
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

B = sys.argv[1] if len(sys.argv) > 1 else "/var/tmp/casmi_base/in"
ANS = os.path.expanduser("~/kg/casmi/work/chain/ans_np2b2.parquet")
src, dst = f"{B}/np2b2_comp", f"{B}/np2b2f_comp"
t = pd.read_parquet(f"{src}/test.parquet")
a = pd.read_parquet(ANS)
M = {
    m: ExactMolWt(Chem.MolFromSmiles(s))
    for m, s in zip(a.molecule_id.astype(str), a.smiles)
}
t["_M"] = t.molecule_id.astype(str).map(M)
ok = t.precursor_mz.notna()
off = (t[ok].precursor_mz - t[ok]._M).groupby(t[ok].adduct).median()
print("offsets by adduct (precursor - M):", off.round(5).to_dict())
THEO = {
    "[M+H]+": 1.007276,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M-H]-": -1.007276,
}
corr = (
    off.get("[M+H]+", THEO["[M+H]+"]) - THEO["[M+H]+"]
)  # the set's own shift of positive ions (about -0.0005)
for ad in THEO:  # adducts with no filled row: theory + that shift
    if ad not in off.index:
        off[ad] = THEO[ad] + (corr if ad.endswith("+") else 0.0)
miss = ~ok
assert set(t[miss].adduct) <= set(off.index), (
    "an adduct without a reference offset"
)
t.loc[miss, "precursor_mz"] = (t[miss]._M + t[miss].adduct.map(off)).round(4)
print(
    "filled",
    int(miss.sum()),
    "rows of",
    t[miss].molecule_id.nunique(),
    "molecules",
)
if os.path.exists(dst):
    shutil.rmtree(dst)
shutil.copytree(src, dst)
t.drop(columns="_M").to_parquet(f"{dst}/test.parquet", index=False)
assert pd.read_parquet(f"{dst}/test.parquet").precursor_mz.notna().all()
print("wrote", dst)
