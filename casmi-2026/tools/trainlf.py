#!/usr/bin/env python3
"""11-27 Trust CV v3 (PLAN.md): the competition train WITHOUT the CV queries' spectra and the hidden CV answers, for retraining the chain's
learned scorers (tools/kit_train.py). The public scorers (sanpier kit v1, popwenman v80, ...) were trained on all 2,539,608 rows, so in the CV
they score the very np-examples spectra they memorised (cv2a/cv2b A1/A2) -> the CV chain's neural evidence is too good there.
  drop_mask(lib, key, drop_keys, drop_libs=("enveda-np-examples",)) -> rows to drop (a query library, or an InChIKey14 in drop_keys)
  build(train_path, answer_parquets, out, sets=("A2", "C3")) -> {rows_in, rows_out, dropped_lib, dropped_keys}; writes out/train.parquet
      (row groups streamed) and copies test.parquet / sample_submission.csv from train_path's directory.
Kept on purpose: other libraries' spectra of A1 answers (class 1: the structure has public spectra, as in the hidden test).
The keys of `sets` are matched as the official ik14c AND the raw InChIKey14 of the answer SMILES (train.parquet's inchikey14 is raw).
usage: trainlf.py TRAIN_PARQUET OUT_DIR ANSWERS.parquet ...      Tests: tests/test_trainlf.py."""

import shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

QUERY_LIBS = ("enveda-np-examples",)


def drop_mask(lib, key, drop_keys, drop_libs=QUERY_LIBS):
    lib = pd.Series(lib).astype(str)
    key = pd.Series(key).astype(str)
    return (lib.isin(list(drop_libs)) | key.isin(set(drop_keys))).to_numpy()


def raw14(smiles):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def answer_keys(paths, sets=("A2", "C3")):
    keys = set()
    for p in paths:
        a = pd.read_parquet(p)
        a = a[a["set"].isin(sets)]
        keys |= set(a["ik14c"].dropna().astype(str))
        keys |= {k for k in map(raw14, a["smiles"]) if k}
    return keys


def build(train_path, answer_parquets, out, sets=("A2", "C3")):
    train_path, out = Path(train_path), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keys = answer_keys(answer_parquets, sets)
    pf = pq.ParquetFile(train_path)
    w = None
    n = dict(rows_in=0, rows_out=0, dropped_lib=0, dropped_keys=0)
    tmp = out / "train.parquet.part"
    try:
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i)
            lib = t.column("ingest_lib").to_pandas()
            key = t.column("inchikey14").to_pandas()
            bl = lib.astype(str).isin(list(QUERY_LIBS)).to_numpy()
            bk = key.astype(str).isin(keys).to_numpy() & ~bl
            keep = ~(bl | bk)
            n["rows_in"] += len(t)
            n["dropped_lib"] += int(bl.sum())
            n["dropped_keys"] += int(bk.sum())
            n["rows_out"] += int(keep.sum())
            if w is None:
                w = pq.ParquetWriter(tmp, t.schema)
            w.write_table(t.filter(pa.array(keep)))
    finally:
        if w is not None:
            w.close()
    tmp.replace(out / "train.parquet")
    for f in ("test.parquet", "sample_submission.csv"):
        if (train_path.parent / f).exists():
            shutil.copyfile(train_path.parent / f, out / f)
    return n


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[3:], sys.argv[2]))
