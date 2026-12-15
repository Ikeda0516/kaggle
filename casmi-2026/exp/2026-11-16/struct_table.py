"""11-16: one row per canonical key: a representative SMILES, the formula, the monoisotopic mass, the number of train spectra and libraries.
Output /home/yuma/kg/casmi/work/structs.parquet. Run: tools/dock.sh run python exp/2026-11-16/struct_table.py"""

import pyarrow.parquet as pq, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
D = "/home/yuma/kg/casmi"
t = pq.read_table(
    f"{D}/data/train.parquet",
    columns=["normalized_smiles", "molecular_formula", "ingest_lib"],
).to_pandas()
t["ik14c"] = t.normalized_smiles.map(
    pd.read_parquet(f"{D}/work/canon_ik14.parquet")
    .set_index("normalized_smiles")
    .ik14c
).values
g = t.groupby("ik14c").agg(
    smiles=("normalized_smiles", "first"),
    formula=("molecular_formula", "first"),
    n_spec=("ik14c", "size"),
    libs=("ingest_lib", lambda s: ",".join(sorted(set(s)))),
)


def mass(s):
    m = Chem.MolFromSmiles(s)
    return ExactMolWt(m) if m is not None else float("nan")


g["mass"] = [mass(s) for s in g.smiles]
g.reset_index().to_parquet(f"{D}/work/structs.parquet", index=False)
print(
    len(g),
    "structures; mass nan",
    g.mass.isna().sum(),
    "| mass range",
    g.mass.min(),
    g.mass.max(),
    "| formulas",
    g.formula.nunique(),
)
