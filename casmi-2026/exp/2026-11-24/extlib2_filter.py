#!/usr/bin/env python3
"""11-24 H-506 (PLAN.md): a copy of nakhun/casmi26-extlib2 without the cv2a+cv2b answer structures (extlib2 holds ~95% of the A keys; the other
libraries ~30%). Flat format: ext2_meta rows i <-> ext2_{mz,in}_flat[offsets[i]:offsets[i+1]] (offsets has N+1 entries).
Run on DL-BoxII: PYTHONPATH=~/casmi/pylib:~/casmi/exp/2026-11-19 ~/ntl/.venv/bin/python exp/2026-11-24/extlib2_filter.py"""

import os, numpy as np, pandas as pd
from np2_filter import a2_keys, link_copy, replace


def filt(meta, off, mz, it, keys):
    keep = ~meta.inchikey14.astype(str).str[:14].isin(keys).values
    idx = np.flatnonzero(keep)
    lens = (off[1:] - off[:-1])[idx]
    new_off = np.zeros(len(idx) + 1, dtype=off.dtype)
    new_off[1:] = np.cumsum(lens)
    sel = (
        np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
        if len(idx)
        else np.zeros(0, np.int64)
    )
    return (
        meta[keep].reset_index(drop=True),
        new_off,
        mz[sel],
        it[sel],
        int((~keep).sum()),
    )


if __name__ == "__main__":
    B = "/var/tmp/casmi_base/in"
    N = "nakhun__casmi26-extlib2"
    K = "/home/yuma/kg/casmi/work/chain"
    keys = set()
    for s in ("cv2a", "cv2b"):
        keys |= a2_keys(f"{K}/ans_{s}.parquet", ("A1", "A2"))[0]
    d = f"{B}/{N}_cv2"
    link_copy(f"{B}/{N}", d)
    e = f"{d}/extlib2"
    meta = pd.read_parquet(f"{e}/ext2_meta.parquet")
    off = np.load(f"{e}/ext2_offsets.npy", allow_pickle=False)
    mz = np.load(f"{e}/ext2_mz_flat.npy", allow_pickle=False)
    it = np.load(f"{e}/ext2_in_flat.npy", allow_pickle=False)
    assert len(off) == len(meta) + 1 and off[-1] == len(mz) == len(it)
    m2, o2, z2, i2, n = filt(meta, off, mz, it, keys)
    replace(f"{e}/ext2_offsets.npy", lambda p: np.save(p, o2))
    replace(f"{e}/ext2_mz_flat.npy", lambda p: np.save(p, z2))
    replace(f"{e}/ext2_in_flat.npy", lambda p: np.save(p, i2))
    replace(f"{e}/ext2_meta.parquet", lambda p: m2.to_parquet(p, index=False))
    print(f"keys {len(keys)}; dropped {n} of {len(meta)} rows -> {d}")
