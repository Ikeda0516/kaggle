#!/usr/bin/env python3
"""The generated natural-product-like database of Tay et al. 2023 (Scientific Data, figshare 10.6084/m9.figshare.c.6482266, CC0) as a
mass-sorted candidate tier in tools/pcrank.py's format (11-19 H-NP67, PLAN.md; research ledger C-6).

Input: 100million_sampled_smiles.smi (one SMILES per line; untrusted text, only parsed by RDKit). Each line: RDKit parse, stereo removed,
canonical SMILES, plain InChIKey-14 (the duplicate key), exact mass. Duplicates (same key) keep the first.

  np67.py build --src FILE --out PREFIX [--chunk 1000000 --nproc 30]
      -> PREFIXpc_mass.npy (float64, sorted), PREFIXpc_off.npy (int64), PREFIXpc_smiles.npy (uint8), PREFIXpc_key.npy (S14)
Tests: tests/test_np67.py."""

import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np


def one_line(line):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt

    RDLogger.DisableLog("rdApp.*")
    s = line.strip().split()[0] if line and line.strip() else ""
    if not s or len(s) > 300:
        return None
    m = Chem.MolFromSmiles(s)
    if m is None or m.GetNumHeavyAtoms() < 3:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        c = Chem.MolToSmiles(m)
        k = Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None
    return (k, float(ExactMolWt(m)), c) if k and c.isascii() else None


def chunks(path, n):
    with open(path, encoding="ascii", errors="replace") as f:
        buf = []
        for line in f:
            buf.append(line)
            if len(buf) == n:
                yield buf
                buf = []
        if buf:
            yield buf


def build(a):
    t0 = time.time()
    keys, masses, smis = [], [], []
    seen = set()
    n_in = 0
    pool = Pool(a.nproc) if a.nproc > 1 else None
    for ch in chunks(a.src, a.chunk):
        n_in += len(ch)
        res = (
            pool.map(one_line, ch, chunksize=2000)
            if pool
            else list(map(one_line, ch))
        )
        for r in res:
            if r is None or r[0] in seen:
                continue
            seen.add(r[0])
            keys.append(r[0])
            masses.append(r[1])
            smis.append(r[2])
        print(
            f"  {n_in} lines, {len(keys)} unique, {time.time() - t0:.0f} s",
            flush=True,
        )
    if pool:
        pool.close()
    o = np.argsort(np.asarray(masses), kind="stable")
    m = np.asarray(masses)[o]
    b = [smis[i].encode("ascii") for i in o]
    off = np.concatenate([[0], np.cumsum([len(x) for x in b])]).astype(
        np.int64
    )
    for name, arr in (
        ("pc_mass", m),
        ("pc_off", off),
        ("pc_smiles", np.frombuffer(b"".join(b), np.uint8)),
        ("pc_key", np.array([keys[i] for i in o], dtype="S14")),
    ):
        np.save(f"{a.out}{name}.tmp.npy", arr)
        os.replace(f"{a.out}{name}.tmp.npy", f"{a.out}{name}.npy")
    print(
        f"NP67 {len(m)} unique of {n_in} lines, {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build",))
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=1_000_000)
    ap.add_argument("--nproc", type=int, default=30)
    a = ap.parse_args(argv)
    build(a)


if __name__ == "__main__":
    main()
