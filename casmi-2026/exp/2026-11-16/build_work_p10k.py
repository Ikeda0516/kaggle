"""11-16 H-FP10K (PLAN.md): the work directory whose fingerprint is the public FPNet's 10,226 bits (tools/fp10k.py), in the layout the
tools read (CASMI_WORK): fp_morgan2.npy (train structure rows), cv/fp_C_morgan2.npy and pool/db_v2.npz hold the 10k fingerprint (file
names kept so that tools/fpmodel.py, fprank.py and cv2.py run unchanged); everything else is a copy of work/.
The pool structures take the public pool's own rows (work/pool/pool_fp.npy, aligned with pool_meta.parquet); the rest (train structures
that are not in the pool, C) are computed here. --check first compares tools/fp10k.py with the public rows on a sample.
Run: tools/dock.sh run python exp/2026-11-16/build_work_p10k.py --check | --out /home/yuma/kg/casmi/work_p10k"""

import argparse, os, shutil, sys, numpy as np, pandas as pd
from functools import partial
from multiprocessing import Pool

sys.path.insert(0, "tools")
import fp10k as P

W = "/home/yuma/kg/casmi/work"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    bits = np.load(f"{W}/pool/fp_bits.npy", allow_pickle=False).astype(
        np.int64
    )
    pool = pd.read_parquet(
        f"{W}/pool/pool_meta.parquet", columns=["key", "smiles", "pid"]
    )
    PF = np.load(f"{W}/pool/pool_fp.npy", mmap_mode="r", allow_pickle=False)
    nb = len(bits)
    nbytes = (nb + 7) // 8
    print(
        "bits",
        nb,
        "max index",
        int(bits.max()),
        "| pool_fp",
        PF.shape,
        PF.dtype,
        "| pid is the row:",
        bool((pool.pid.values == np.arange(len(pool))).all()),
        flush=True,
    )
    assert PF.shape == (len(pool), nbytes) and bits.max() < P.RAW
    if a.check:
        idx = np.random.default_rng(0).choice(len(pool), 3000, replace=False)
        with Pool(14) as p:
            mine = np.stack(
                p.map(
                    partial(P.packed, bits=bits),
                    pool.smiles.values[idx].tolist(),
                    chunksize=100,
                )
            )
        same = (mine == np.asarray(PF[idx])).all(1)
        d = np.unpackbits(mine ^ np.asarray(PF[idx]), axis=1).sum(1)
        print(
            f"identical rows {same.mean():.4f} | differing bits per row: mean {d.mean():.2f}, max {d.max()} | bits on per row {np.unpackbits(np.asarray(PF[idx]), axis=1).sum(1).mean():.0f}"
        )
        return
    db = pd.read_parquet(f"{W}/pool/db_v2_structs.parquet")
    z = np.load(f"{W}/pool/db_v2.npz", allow_pickle=False)
    pid = dict(zip(pool.key, pool.pid))
    rows = np.array([pid.get(k, -1) for k in db.key], np.int64)
    fp = np.zeros((len(db), nbytes), np.uint8)
    has = rows >= 0
    fp[has] = np.asarray(PF)[rows[has]]
    miss = np.where(~has)[0]
    sc = pd.read_parquet(f"{W}/cv/structs_C.parquet")
    with Pool(14) as p:
        if len(miss):
            fp[miss] = np.stack(
                p.map(
                    partial(P.packed, bits=bits),
                    db.smiles.values[miss].tolist(),
                )
            )
        fpc = np.stack(
            p.map(
                partial(P.packed, bits=bits), sc.smiles.tolist(), chunksize=100
            )
        )
    st = pd.read_parquet(f"{W}/structs.parquet")
    assert (db.key.values[: len(st)] == st.ik14c.values).all()
    for d in ("cv", "pool"):
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    np.save(f"{a.out}/fp_morgan2.npy", fp[: len(st)])
    np.save(f"{a.out}/cv/fp_C_morgan2.npy", fpc)
    np.savez(
        f"{a.out}/pool/db_v2.npz",
        key=z["key"],
        mass=z["mass"],
        fp=fp,
        train_row=z["train_row"],
    )
    for f in (
        "specs64.npz",
        "train_meta.npz",
        "structs.parquet",
        "cv/queries_A.parquet",
        "cv/queries_B.parquet",
        "cv/queries_C.npz",
        "cv/structs_C.parquet",
    ):
        shutil.copyfile(f"{W}/{f}", f"{a.out}/{f}")
    print(
        f"work_p10k: {len(db)} DB rows ({len(miss)} computed here), C {len(sc)}, {nbytes} bytes per fingerprint -> {a.out}"
    )


if __name__ == "__main__":
    main()
