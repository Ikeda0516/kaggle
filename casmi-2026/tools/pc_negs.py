#!/usr/bin/env python3
"""PubChem-scale negatives for FLARE (11-18 H-FLARE-PC, PLAN.md).

FLARE learned against same-mass structures of our DB (~0.7 M structures); a class-2 query competes against the PubChem tier (1.06 億, a median
of ~8,000 candidates in its mass window; H-C2PC). Here a uniform random sample of the tier (tools/pcrank.Tier, read without pickle) becomes
a pool of negatives: graphs (tools/flare.graph_of), masses (sorted), plain InChIKey-14 keys. Pool rows whose key is an evaluation structure
(query sets A, B, C) are dropped, so the CV never trains against its own answers; at training time a pool row with the positive's key is
replaced (st_pkey.npy: the plain key of every row of structs.parquet).

  pc_negs.py build [--tier PREFIX --n 3000000 --nproc 16 --seed 0]  -> $CASMI_WORK/pc_negs.npz (ptr, x, eptr, e, mass, key), st_pkey.npy
  pc_negs.py fp [--bits FILE | --fp morgan]   -> $CASMI_WORK/pc_negs_fp.npy (the first stage's packed fingerprints of the pool; H-FR-PC)
  fprank.py train --pc_k N  the same for the first stage
  flare.py train --pc_k N   puts N pool rows within 10 ppm of the positive's mass among the K negatives (in place of random DB ones)
Tests: tests/test_pc_negs.py."""

import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpmodel as F

D = F.D


def draw_by_mass(masses, pool_mass, k, rng, ppm=10.0):
    """for each mass: k pool rows within ppm (uniform, with replacement), else the k nearest rows -> [len(masses), k] indices"""
    tol = masses * ppm * 1e-6
    lo = np.searchsorted(pool_mass, masses - tol, "left")
    hi = np.searchsorted(pool_mass, masses + tol, "right")
    out = np.empty((len(masses), k), np.int64)
    n = len(pool_mass)
    for i in range(len(masses)):
        if hi[i] > lo[i]:
            out[i] = lo[i] + rng.integers(0, hi[i] - lo[i], k)
        else:
            c = np.searchsorted(pool_mass, masses[i])
            cand = np.arange(max(0, c - k), min(n, c + k))
            cand = cand[
                np.argsort(np.abs(pool_mass[cand] - masses[i]), kind="stable")
            ][:k]
            out[i] = np.resize(cand, k)
    return out


def _pkey(s):
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    try:
        return Chem.MolToInchiKey(m)[:14] if m is not None else ""
    except Exception:
        return ""


def _row(s):
    import flare as L

    k = _pkey(s)
    if not k:
        return None
    x, e = L.graph_of(s)
    return (k, x, e) if len(x) > 1 else None


def build(a):
    import flare as L, pcrank as P

    t0 = time.time()
    T = P.Tier(a.tier)
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(len(T), min(a.n, len(T)), replace=False))
    smi = [T.smiles(i) for i in idx]
    mass = np.asarray(T.mass[idx], np.float64)
    st = pd.read_parquet(f"{D}/structs.parquet", columns=["ik14c", "smiles"])
    s_of = dict(zip(st.ik14c.astype(str), st.smiles))
    ev = set()
    for name in ("A", "B"):
        p = f"{D}/cv/queries_{name}.parquet"
        if os.path.exists(p):
            ev |= set(pd.read_parquet(p).ik14c.astype(str))
    evs = [s_of[k] for k in ev if k in s_of]
    if os.path.exists(f"{D}/cv/structs_C.parquet"):
        evs += pd.read_parquet(f"{D}/cv/structs_C.parquet").smiles.tolist()
    mp = (
        (lambda f, xs: list(map(f, xs)))
        if a.nproc == 1
        else (lambda f, xs: Pool(a.nproc).map(f, xs, chunksize=256))
    )
    evk = set(mp(_pkey, evs)) - {""}
    rows = mp(_row, smi)
    keep = [i for i, r in enumerate(rows) if r is not None and r[0] not in evk]
    o = np.argsort(mass[keep], kind="stable")
    keep = [keep[i] for i in o]
    pk = L.pack([(rows[i][1], rows[i][2]) for i in keep])
    np.savez(
        f"{D}/pc_negs.npz.tmp.npz",
        mass=mass[keep],
        key=np.array([rows[i][0] for i in keep], dtype="S14"),
        row=idx[keep],
        **pk,
    )
    os.replace(f"{D}/pc_negs.npz.tmp.npz", f"{D}/pc_negs.npz")
    np.save(
        f"{D}/st_pkey.npy",
        np.array(mp(_pkey, st.smiles.tolist()), dtype="S14"),
    )
    print(
        f"PC_NEGS {len(keep)} of {len(idx)} sampled rows (dropped {sum(r is None for r in rows)} unreadable, "
        f"{sum(1 for r in rows if r is not None and r[0] in evk)} evaluation structures), {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )


def _fp(s):
    return G_["fpfn"](s)


G_ = {}


def fingerprints(a):
    """11-18 H-FR-PC: the first stage's packed fingerprint of every pool row (the DB's width) -> $CASMI_WORK/pc_negs_fp.npy"""
    import pcrank as P, cv2 as V

    T = P.Tier(a.tier)
    z = np.load(f"{D}/pc_negs.npz", allow_pickle=False)
    nby = V.load_db(D)["fp"].shape[1]
    if a.fp == "morgan":
        G_["fpfn"] = F.morgan_packed
    else:
        import fp10k

        bidx = np.load(a.bits or f"{D}/pool/fp_bits.npy").astype(np.int64)
        G_["fpfn"] = lambda s_: np.pad(
            fp10k.packed(s_, bidx), (0, nby - (len(bidx) + 7) // 8)
        )
    smi = [T.smiles(int(i)) for i in z["row"]]
    out = (
        list(map(_fp, smi))
        if a.nproc == 1
        else Pool(a.nproc).map(_fp, smi, chunksize=512)
    )
    np.save(f"{D}/pc_negs_fp.npy", np.stack(out).astype(np.uint8))
    print(f"PC_NEGS_FP {len(out)} x {nby} bytes", flush=True)


def main(argv=None):
    import pcrank as P

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "fp"))
    ap.add_argument("--tier", default=P.TIER)
    ap.add_argument("--fp", choices=("p10k", "morgan"), default="p10k")
    ap.add_argument("--bits")
    ap.add_argument("--n", type=int, default=3_000_000)
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    {"build": build, "fp": fingerprints}[a.cmd](a)


if __name__ == "__main__":
    main()
