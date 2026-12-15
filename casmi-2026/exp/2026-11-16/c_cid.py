"""11-16: which structures of query set C have a PubChem CID in the Zenodo release (the stand-in of novelty class 2; without = class 3)
-> work/cv/structs_C_cid.parquet (ik14c, has_cid). Run: tools/dock.sh run python exp/2026-11-16/c_cid.py"""

import pyarrow.parquet as pq, pandas as pd

D = "/home/yuma/kg/casmi"
m = pq.read_table(
    f"{D}/ext/zenodo_21346580/enveda-180.parquet",
    columns=["smiles", "pubchem_cid"],
).to_pandas()
has = (
    m.pubchem_cid.fillna("")
    .astype(str)
    .str.strip()
    .replace({"nan": "", "None": ""})
    != ""
)
g = pd.DataFrame({"smiles": m.smiles, "has": has}).groupby("smiles").has.max()
sc = pd.read_parquet(f"{D}/work/cv/structs_C.parquet")
sc["has_cid"] = sc.smiles.map(g).astype(bool)
sc[["ik14c", "has_cid"]].to_parquet(
    f"{D}/work/cv/structs_C_cid.parquet", index=False
)
print(sc.has_cid.value_counts().to_dict())
