#!/usr/bin/env python3
"""Simulated MS/MS spectra with the public pipeline's GLACIER forward model (11-16, H-SIM in PLAN.md). Runs INSIDE tools/dbox.sh's box
(the package dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/casmi26-glacier is untrusted code; its runner's own functions are
used: setup_env, load_model, Predictor). For every structure: [M+H]+, instrument token QTOF, collision energies 20 / 40 / 60 eV and the
merged spectrum of the three (the runner's `merge`, its stand-in for stepped energies); the 64 most intense peaks of each.
  sim_glacier.py --inp structures.parquet (key, smiles) --out OUT.npz [--shard I/N] [--limit N] [--bs 64]
  OUT.npz: key (str) [n], ce int16 [n] (20, 40, 60; 0 = merged), mz, it float32 [n, 64] (it: max 1), and failed keys.
A partial OUT.npz.part<k> is written every 20,000 structures; a rerun skips the parts that exist. Tests: tests/test_sim.py (pack)."""

import argparse, glob, os, shutil, sys, time
import numpy as np

PKG = "/kaggle/input/v4g/casmi26-glacier"
V4G = "/kaggle/input/v4g"
K = 64
CES = (20.0, 40.0, 60.0)
AD = "[M+H]+"
INS = "QTOF"


def pack(mz, it, k=K):
    """one spectrum -> its k most intense peaks sorted by m/z, zero padded: (mz [k], it [k]) float32, it scaled to max 1"""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    om = np.zeros(k, np.float32)
    oi = np.zeros(k, np.float32)
    ok = (mz > 0) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return om, oi
    if len(mz) > k:
        s = np.argsort(-it, kind="stable")[:k]
        mz, it = mz[s], it[s]
    o = np.argsort(mz)
    om[: len(mz)] = mz[o]
    oi[: len(mz)] = it[o] / it.max()
    return om, oi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=20000)
    a = ap.parse_args(argv)
    import pandas as pd

    st = pd.read_parquet(a.inp, columns=["key", "smiles"])
    i, n = map(int, a.shard.split("/"))
    st = st.iloc[i::n]
    if a.limit:
        st = st.iloc[: a.limit]
    wh = "/kaggle/working/wheels"
    os.makedirs(
        wh, exist_ok=True
    )  # the pure-python wheels of the ICEBERG package + this Python's RDKit 2025.03
    for w in glob.glob(
        f"{V4G}/casmi26-iceberg/wheels/*py3-none-any.whl.ice"
    ) + glob.glob(
        f"{V4G}/rdkit-wheels/rdkit-2025.3.6-cp{sys.version_info[0]}{sys.version_info[1]}-*.whl"
    ):
        d = os.path.join(wh, os.path.basename(w))
        if not os.path.exists(d):
            shutil.copyfile(w, d)
    sys.path.insert(0, PKG)
    import gl_runner as GR

    ga = GR.parse(
        [
            PKG,
            "x",
            "y",
            "--device",
            "cuda",
            "--site",
            "/kaggle/working/ice_site",
            "--wheels",
            wh,
            "--bs",
            str(a.bs),
            "--nondeterministic",
        ]
    )
    log = GR.Log()
    GR.setup_env(ga, log)
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GR.load_model(PKG, dev, log)
    P = GR.Predictor(model, dev, ga.bs, log)
    t0 = time.time()
    keys = st.key.tolist()
    smis = st.smiles.tolist()
    nparts = 0
    for c0 in range(0, len(keys), a.chunk):
        part = f"{a.out}.part{c0 // a.chunk:04d}.npz"
        nparts += 1
        if os.path.exists(part):
            continue
        K_, CE_, MZ, IT, bad = [], [], [], [], []
        for b0 in range(c0, min(c0 + a.chunk, len(keys)), 2000):
            ks = keys[b0 : b0 + 2000]
            ss = smis[b0 : b0 + 2000]
            ok = [GR.smiles_ok(s)[0] for s in ss]
            P.predict(
                {(s, AD, INS, ce) for s, o in zip(ss, ok) if o for ce in CES},
                float("inf"),
            )
            for k, s, o in zip(ks, ss, ok):
                sp = (
                    [P.cache.get((s, AD, INS, ce)) for ce in CES]
                    if o
                    else [None] * 3
                )
                if any(x is None for x in sp):
                    bad.append(k)
                    continue
                for ce, x in zip(CES, sp):
                    m, t = pack(x[0], x[1])
                    K_.append(k)
                    CE_.append(int(ce))
                    MZ.append(m)
                    IT.append(t)
                mm, tt = GR.merge(sp)
                m, t = pack(mm, tt)
                K_.append(k)
                CE_.append(0)
                MZ.append(m)
                IT.append(t)
            P.cache.clear()
            P.pcache.clear()
            GR._CANON.clear()
            log(
                f"{b0 + len(ks)}/{len(keys)} structures, {len(K_)} spectra in this part, {len(bad)} failed, {(b0 + len(ks)) / max(time.time() - t0, 1):.1f} structures/s"
            )
        tmp = part + ".tmp.npz"
        np.savez(
            tmp,
            key=np.array(K_, dtype=str),
            ce=np.array(CE_, np.int16),
            mz=np.stack(MZ) if MZ else np.zeros((0, K), np.float32),
            it=np.stack(IT) if IT else np.zeros((0, K), np.float32),
            failed=np.array(bad, dtype=str),
        )
        os.replace(tmp, part)
    parts = [
        np.load(f"{a.out}.part{j:04d}.npz", allow_pickle=False)
        for j in range(nparts)
    ]
    np.savez(
        a.out,
        **{
            f: np.concatenate([p[f] for p in parts])
            for f in ("key", "ce", "mz", "it", "failed")
        },
    )
    print(
        "SIM_DONE",
        a.out,
        sum(len(p["key"]) for p in parts),
        "spectra,",
        sum(len(p["failed"]) for p in parts),
        "structures failed,",
        round((time.time() - t0) / 60, 1),
        "min",
        flush=True,
    )


if __name__ == "__main__":
    main()
