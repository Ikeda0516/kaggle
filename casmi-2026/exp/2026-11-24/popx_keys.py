#!/usr/bin/env python3
"""11-25 H-POPX: standard InChIKey-14 of every candidate of the chain's submissions (0.492 cv2a/cv2b/np2b2, 0.505 cv2a/cv2b) and of the answers."""

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
C = "/home/yuma/kg/casmi/work/chain"
smi = set()
for f in [
    "sub_492_cv2a",
    "sub_492_cv2b",
    "sub_492_np2b",
    "sub_505_cv2a",
    "sub_505_cv2b",
]:
    s = pd.read_csv(f"{C}/{f}.csv")
    [
        smi.update(t.strip() for t in str(v).split(";")[:25])
        for v in s.iloc[:, 1].fillna("")
    ]
for a in ["ans_cv2a", "ans_cv2b", "ans_np2b2"]:
    smi.update(pd.read_parquet(f"{C}/{a}.parquet").smiles)
rows = []
for x in smi:
    m = Chem.MolFromSmiles(x) if x and len(x) < 2000 else None
    if m is not None:
        rows.append((x, Chem.MolToInchiKey(m)[:14]))
d = pd.DataFrame(rows, columns=["smiles", "sik14"])
d.to_parquet(f"{C}/popx_keys.parquet", index=False)
print(len(d), d.sik14.nunique())
