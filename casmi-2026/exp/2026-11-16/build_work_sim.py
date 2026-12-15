"""11-16 H-SIM (PLAN.md): the work directory with simulated spectra, in the layout tools/fpmodel.py / tools/fprank.py read (CASMI_WORK):
  structs.parquet   the v2 DB's structures in the DB's order (ik14c, smiles, mass), then "<key>#sim" copies of the CV query structures
                    (scene S2': their SIMULATED spectra may be learned, their real ones never; --strict leaves these spectra out = scene S2)
  fp_morgan2.npy    the same rows
  specs64.npz       the real train spectra (rows unchanged, so cv/queries_* stay valid) + the simulated ones, preprocessed as the real ones
                    (tools/specs.top_peaks: sqrt intensities, L2 norm); precursor = mass + proton
  train_meta.npz    struct, adduct ([M+H]+ = 0), mode 0, instr 1 (GLACIER's QTOF token), ce (20 / 40 / 60; the merged spectrum = 40)
  cv/, pool/        copies (small)
Run: tools/dock.sh run python exp/2026-11-16/build_work_sim.py --sim FILE.npz ... --out /home/yuma/kg/casmi/work_sim [--strict]"""

import argparse, os, shutil, sys, numpy as np, pandas as pd

sys.path.insert(0, "tools")
W = "/home/yuma/kg/casmi/work"
PROTON = 1.007276467


def prep(mz, it, prec):
    """simulated peaks [n, 64] (max 1) -> the real spectra's form: nothing above precursor + 2, sqrt, L2 norm"""
    it = np.where(
        (mz > 0) & (mz <= prec[:, None] + 2.0) & (it >= 0.001), it, 0.0
    )
    mz = np.where(it > 0, mz, 0.0)
    w = np.sqrt(it)
    n = np.linalg.norm(w, axis=1, keepdims=True)
    w = np.where(n > 0, w / np.maximum(n, 1e-12), 0.0)
    o = np.argsort(
        np.where(mz > 0, mz, np.inf), axis=1
    )  # the peaks first (by m/z), the padding last
    return np.take_along_axis(mz, o, 1).astype(np.float32), np.take_along_axis(
        w, o, 1
    ).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument(
        "--base",
        default=W,
        help="11-17: the work directory whose fingerprints / pool / queries are used (work_p10k for the 10,226 bits)",
    )
    a = ap.parse_args()
    globals()["W"] = a.base
    os.makedirs(f"{a.out}/cv", exist_ok=True)
    os.makedirs(f"{a.out}/pool", exist_ok=True)
    db = pd.read_parquet(f"{W}/pool/db_v2_structs.parquet")
    z = np.load(f"{W}/pool/db_v2.npz", allow_pickle=False)
    assert (z["key"] == db.key.values).all()
    q = set(pd.read_parquet(f"{W}/cv/queries_A.parquet").ik14c) | set(
        pd.read_parquet(f"{W}/cv/queries_B.parquet").ik14c
    )
    S = [np.load(f, allow_pickle=False) for f in a.sim]
    key = np.concatenate([s["key"] for s in S])
    ce = np.concatenate([s["ce"] for s in S])
    mz = np.concatenate([s["mz"] for s in S])
    it = np.concatenate([s["it"] for s in S])
    print(
        "simulated spectra",
        len(key),
        "structures",
        len(set(key.tolist())),
        flush=True,
    )
    isq = np.isin(key, list(q))
    if a.strict:
        keep = ~isq
        key, ce, mz, it, isq = (
            key[keep],
            ce[keep],
            mz[keep],
            it[keep],
            isq[keep],
        )
    row = {k: i for i, k in enumerate(db.key.tolist())}
    qk = sorted(set(key[isq].tolist()))
    qrow = {k: len(db) + i for i, k in enumerate(qk)}
    struct = np.array(
        [qrow[k] if s else row[k] for k, s in zip(key.tolist(), isq)], np.int32
    )
    mass = db.mass.values[[row[k] for k in key.tolist()]]
    prec = (mass + PROTON).astype(np.float32)
    m2, w2 = prep(
        mz.astype(np.float64), it.astype(np.float64), prec.astype(np.float64)
    )
    npk = (w2 > 0).sum(1).astype(np.int16)
    st = pd.concat(
        [
            pd.DataFrame(
                {"ik14c": db.key, "smiles": db.smiles, "mass": db.mass}
            ),
            pd.DataFrame(
                {
                    "ik14c": [k + "#sim" for k in qk],
                    "smiles": db.smiles.values[[row[k] for k in qk]],
                    "mass": db.mass.values[[row[k] for k in qk]],
                }
            ),
        ],
        ignore_index=True,
    )
    st.to_parquet(f"{a.out}/structs.parquet", index=False)
    np.save(
        f"{a.out}/fp_morgan2.npy",
        np.concatenate([z["fp"], z["fp"][[row[k] for k in qk]]]),
    )
    R = np.load(f"{W}/specs64.npz")
    M = np.load(f"{W}/train_meta.npz")
    n = len(key)
    np.savez(
        f"{a.out}/specs64.npz",
        mz=np.concatenate([R["mz"], m2]),
        it=np.concatenate([R["it"], w2]),
        prec=np.concatenate([R["prec"], prec]),
        ce_mean=np.concatenate(
            [R["ce_mean"], np.where(ce == 0, 40, ce).astype(np.float32)]
        ),
        npk=np.concatenate([R["npk"], npk]),
    )
    np.savez(
        f"{a.out}/train_meta.npz",
        struct=np.concatenate([M["struct"], struct]),
        adduct=np.concatenate([M["adduct"], np.zeros(n, np.int8)]),
        mode=np.concatenate([M["mode"], np.zeros(n, np.int8)]),
        instr=np.concatenate([M["instr"], np.ones(n, np.int8)]),
        ce=np.concatenate(
            [M["ce"], np.where(ce == 0, 40, ce).astype(np.float32)]
        ),
        lib=np.concatenate([M["lib"], np.full(n, -1, np.int8)]),
    )
    for f in (
        "queries_A.parquet",
        "queries_B.parquet",
        "queries_C.npz",
        "structs_C.parquet",
        "fp_C_morgan2.npy",
    ):
        shutil.copyfile(f"{W}/cv/{f}", f"{a.out}/cv/{f}")
    shutil.copyfile(f"{W}/pool/db_v2.npz", f"{a.out}/pool/db_v2.npz")
    print(
        f"work_sim: {len(st)} structure rows ({len(qk)} query copies), {len(M['struct'])} real + {n} simulated spectra, empty simulated spectra {(npk == 0).sum()}, peaks per simulated spectrum {npk.mean():.1f}"
    )


if __name__ == "__main__":
    main()
