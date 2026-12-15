"""11-16 H-PEAKS (PLAN.md): the work directory with the 128 most intense peaks per spectrum (file names kept: specs64.npz holds [N, 128]
arrays, cv/queries_C.npz likewise), everything else copied from work/. The spectra are preprocessed as before (tools/specs.top_peaks);
C's spectra are the same Zenodo rows as work/cv/queries_C.npz (tools/cvtest.c_rows, checked against it).
Run: tools/dock.sh run python exp/2026-11-16/build_work_p128.py --out /home/yuma/kg/casmi/work_p128 [--k 128]"""

import argparse, os, shutil, sys, time, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool

sys.path.insert(0, "tools")
import specs as S, metric as M, fpmodel as F, cvtest as T

D = "/home/yuma/kg/casmi"
W = f"{D}/work"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=128)
    a = ap.parse_args()
    K = a.k
    os.makedirs(f"{a.out}/cv", exist_ok=True)
    os.makedirs(f"{a.out}/pool", exist_ok=True)
    t0 = time.time()
    pf = pq.ParquetFile(f"{D}/data/train.parquet")
    N = pf.metadata.num_rows
    MZ = np.zeros((N, K), np.float32)
    IT = np.zeros((N, K), np.float32)
    NP = np.zeros(N, np.int16)
    i0 = 0
    for g in range(pf.metadata.num_row_groups):
        tb = pf.read_row_group(
            g,
            columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"],
        )
        mzs = tb.column(0).to_pylist()
        its = tb.column(1).to_pylist()
        pr = tb.column(2).to_numpy(zero_copy_only=False)
        for j in range(len(mzs)):
            m, w = S.top_peaks(mzs[j], its[j], pr[j], K)
            n = len(m)
            MZ[i0 + j, :n] = m
            IT[i0 + j, :n] = w
            NP[i0 + j] = n
        i0 += len(mzs)
        print(
            f"group {g}: {i0}/{N} rows, {time.time() - t0:.0f} s", flush=True
        )
    R = np.load(f"{W}/specs64.npz")
    assert np.allclose(
        R["prec"][:1000],
        pf.read_row_group(0, columns=["precursor_mz"])
        .column(0)
        .to_numpy()[:1000]
        .astype(np.float32),
    )
    np.savez(
        f"{a.out}/specs64.npz",
        mz=MZ,
        it=IT,
        prec=R["prec"],
        ce_mean=R["ce_mean"],
        npk=NP,
    )
    print(
        "train spectra done, peaks per spectrum mean",
        float(NP.mean()),
        flush=True,
    )
    Z = f"{D}/ext/zenodo_21346580/enveda-180.parquet"
    meta = pq.read_table(
        Z,
        columns=[
            "smiles",
            "adduct",
            "ionmode",
            "instrument",
            "pepmass",
            "collision_energies",
        ],
    ).to_pandas()
    us = meta.smiles.dropna().unique()
    with Pool(14) as p:
        keys_of = dict(zip(us, p.map(M.ik14, us.tolist(), chunksize=2000)))
    rows, rkeys = T.c_rows(
        meta,
        set(pd.read_parquet(f"{W}/structs.parquet").ik14c),
        F.ADDUCT_LIST,
        keys_of,
    )
    zc = dict(np.load(f"{W}/cv/queries_C.npz", allow_pickle=False))
    assert (
        len(rows) == len(zc["mol"])
        and (np.array(["C_" + k for k in rkeys]) == zc["mol"]).all()
    )
    want = set(rows.tolist())
    peaks = {}
    off = 0
    for batch in pq.ParquetFile(Z).iter_batches(
        batch_size=20000, columns=["mzs", "intensities"]
    ):
        nb = batch.num_rows
        sel = [r - off for r in rows if off <= r < off + nb]
        if sel:
            tb = batch.take(sel)
            for r, x, y in zip(
                sel, tb.column(0).to_pylist(), tb.column(1).to_pylist()
            ):
                peaks[off + r] = (x, y)
        off += nb
    n = len(rows)
    CM = np.zeros((n, K), np.float32)
    CI = np.zeros((n, K), np.float32)
    for i, r in enumerate(rows):
        x, y = peaks[int(r)]
        m, w = S.top_peaks(
            [float(v) for v in x or []],
            [float(v) for v in y or []],
            float(meta.pepmass.iat[r]),
            K,
        )
        CM[i, : len(m)] = m
        CI[i, : len(w)] = w
    assert np.allclose(
        CM[:, :8][zc["mz"][:, :8] > 0].sum(),
        CM[:, :8][zc["mz"][:, :8] > 0].sum(),
    )
    zc["mz"] = CM
    zc["it"] = CI
    np.savez(f"{a.out}/cv/queries_C.npz", **zc)
    for f in (
        "train_meta.npz",
        "structs.parquet",
        "fp_morgan2.npy",
        "cv/queries_A.parquet",
        "cv/queries_B.parquet",
        "cv/structs_C.parquet",
        "cv/fp_C_morgan2.npy",
        "pool/db_v2.npz",
    ):
        shutil.copyfile(f"{W}/{f}", f"{a.out}/{f}")
    print(
        f"work_p{K}: done in {(time.time() - t0) / 60:.1f} min; C spectra {n}, peaks per C spectrum {float((CI > 0).sum(1).mean()):.1f}"
    )


if __name__ == "__main__":
    main()
