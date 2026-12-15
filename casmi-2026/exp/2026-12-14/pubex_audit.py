"""12-13 Task 2 (PLAN.md): do the pubex cell's keys miss any copy of the 250 published examples? Report only.

  tools/dock.sh run python exp/2026-12-14/pubex_audit.py
The cell compares RAW InChIKey14 (train's column against RDKit's key of each candidate); the metric compares the key of the canonical
tautomer without stereo. A candidate that is an example for the metric but not for the cell is a leak of the cell."""

import glob
import sys
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.dataset as ds
from rdkit import Chem, RDLogger

sys.path.insert(0, "tools")
import metric  # noqa: E402

RDLogger.DisableLog("rdApp.*")
K = Path("/home/yuma/kg/casmi")
tr = sorted(glob.glob(str(K / "data/**/train.parquet"), recursive=True), key=len)[0]
t = ds.dataset(tr).to_table(columns=["inchikey14", "normalized_smiles", "ingest_lib", "adduct", "ionization_mode"],
                            filter=pc.field("ingest_lib") == "enveda-np-examples").to_pandas()
print(tr, "spectra", len(t), "structures", t.inchikey14.nunique(), "null keys", int(t.inchikey14.isna().sum()))
u = t.drop_duplicates("inchikey14")


def raw(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


u = u.assign(raw=[raw(s) for s in u.normalized_smiles], mk=[metric.ik14(s) for s in u.normalized_smiles],
             parts=[s.count(".") for s in u.normalized_smiles], chg=[Chem.GetFormalCharge(Chem.MolFromSmiles(s)) for s in u.normalized_smiles])
print("column key != RDKit raw key:", int((u.raw != u.inchikey14).sum()), "| raw != metric key:", int((u.raw != u.mk).sum()),
      "| metric keys", u.mk.nunique(), "| salts", int((u.parts > 0).sum()), "| charged", int((u.chg != 0).sum()))
print(u[(u.raw != u.inchikey14) | (u.parts > 0) | (u.chg != 0)][["inchikey14", "raw", "mk", "normalized_smiles"]].to_string()[:3000])
u[["inchikey14", "raw", "mk", "normalized_smiles"]].to_parquet(K / "work/endgame/examples250.parquet")
