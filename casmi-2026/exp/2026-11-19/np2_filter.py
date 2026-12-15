#!/usr/bin/env python3
"""11-19 H-NP2 (PLAN.md): copies of the chain's spectral libraries without the A2 structures of one chain-CV set, so that for the chain A2
becomes "a natural product that is in the candidate databases but has no reference spectrum" (class 2), as far as files allow.

Filtered (spectra only; candidate-structure tables stay, since class 2 is in the databases):
  MassBank (samartalwar/casmi-2026-spectral-library-massbankharmonized): spectra.parquet, structures_with_fingerprints.parquet and
      spectra_preview.csv rows whose InChIKey-14 is an A2 key.
  extlib (takumuhata/casmi26-extlib): the rows of ext_meta.parquet, ext_mz.npy and ext_in.npy (one spectrum per row, aligned) with an A2 key.
Not filtered (known remaining leaks, written to the report): model weights trained on train.parquet, the knowledge table's
external_reference_spectra (21 of the 500 A keys; its files refer to each other by row) and training_observed_losses.

  np2_filter.py --answers ANSWERS.parquet --tag np2a [--base /var/tmp/casmi_base]
      -> $B/in/<dataset>_<tag>/ (hard links to the original files, the filtered files written new) and a line per file
Run on DL-BoxII (the datasets are there); untrusted inputs are read as parquet / npy without pickle."""

import argparse, os, shutil, sys
import numpy as np, pandas as pd

MB = "samartalwar__casmi-2026-spectral-library-massbankharmonized"
EXT = "takumuhata__casmi26-extlib"


def a2_keys(answers, sets=("A2",)):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    a = pd.read_parquet(answers)
    a = a[a.set.isin(sets)]
    keys = set(a.ik14c.astype(str))
    for s in a.smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            keys.add(Chem.MolToInchiKey(m)[:14])
    return keys, len(a)


def link_copy(src, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


def replace(path, write):
    os.unlink(path)
    write(path)  # never write through a hard link to the original


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="/var/tmp/casmi_base")
    ap.add_argument(
        "--sets", nargs="+", default=["A2"], help="11-19 H-NP2b: N2 N3"
    )
    a = ap.parse_args(argv)
    keys, n = a2_keys(a.answers, tuple(a.sets))
    print(f"{'/'.join(a.sets)} molecules {n}, keys {len(keys)}")
    inn = f"{a.base}/in"
    d = f"{inn}/{MB}_{a.tag}"
    link_copy(f"{inn}/{MB}", d)
    for f, col in (
        ("spectra.parquet", "inchikey"),
        ("structures_with_fingerprints.parquet", "inchikey"),
    ):
        t = pd.read_parquet(f"{d}/{f}")
        drop = t[col].astype(str).str[:14].isin(keys)
        replace(f"{d}/{f}", lambda p: t[~drop].to_parquet(p, index=False))
        print(f"{MB}/{f}: dropped {int(drop.sum())} of {len(t)} rows")
    t = pd.read_csv(f"{d}/spectra_preview.csv", dtype=str)
    drop = t["inchikey"].astype(str).str[:14].isin(keys)
    replace(
        f"{d}/spectra_preview.csv", lambda p: t[~drop].to_csv(p, index=False)
    )
    print(
        f"{MB}/spectra_preview.csv: dropped {int(drop.sum())} of {len(t)} rows"
    )
    d = f"{inn}/{EXT}_{a.tag}"
    link_copy(f"{inn}/{EXT}", d)
    meta = pd.read_parquet(f"{d}/ext_meta.parquet")
    keep = ~meta.inchikey14.astype(str).str[:14].isin(keys).values
    for f in ("ext_mz.npy", "ext_in.npy"):
        arr = np.load(f"{d}/{f}", allow_pickle=False)
        assert len(arr) == len(meta), f
        replace(f"{d}/{f}", lambda p, arr=arr: np.save(p, arr[keep]))
    replace(
        f"{d}/ext_meta.parquet",
        lambda p: meta[keep].to_parquet(p, index=False),
    )
    print(
        f"{EXT}/ext_meta+ext_mz+ext_in: dropped {int((~keep).sum())} of {len(meta)} rows"
    )


if __name__ == "__main__":
    main()
