#!/usr/bin/env python3
"""11-27 Trust CV v3 (2c, PLAN.md): copies of the 0.505/0.509 chains' spectral libraries without the hidden answers of one cv2 set (A2 + C3),
so that A2 is class 2 for the chain as far as files allow (EXP-055 did this for MassBank + takumuhata's extlib on the 0.492 chain; the 0.505
and 0.509 chains mount MassBank and GNPS-full instead, unfiltered in their cv2 runs: 99-104 of 125 A2 structures in MassBank, 32-43 in GNPS-full).
  cv2lib.py --answers ANS.parquet --tag TAG [--base /var/tmp/casmi_base]
    -> $B/in/samartalwar__casmi-2026-spectral-library-massbankharmonized_TAG and $B/in/taeyangg4__casmi26-extlib-gnps-full_TAG
       (hard links to the originals, the filtered files written new; helpers and the key set from exp/2026-11-19/np2_filter.py)
Use a TAG of its own per experiment (the 11-20 name clash, PLAN.md). Tests: tests/test_cv2lib.py"""

import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2026-11-19"),
)
from np2_filter import a2_keys, link_copy, replace

MB = "samartalwar__casmi-2026-spectral-library-massbankharmonized"
GN = "taeyangg4__casmi26-extlib-gnps-full"


def filter_mb(src, dst, keys):
    link_copy(src, dst)
    out = {}
    for f in ("spectra.parquet", "structures_with_fingerprints.parquet"):
        t = pd.read_parquet(f"{dst}/{f}")
        drop = t["inchikey"].astype(str).str[:14].isin(keys)
        replace(
            f"{dst}/{f}",
            lambda p, t=t, drop=drop: t[~drop].to_parquet(p, index=False),
        )
        out[f] = (int(drop.sum()), len(t))
    if os.path.exists(f"{dst}/spectra_preview.csv"):
        t = pd.read_csv(f"{dst}/spectra_preview.csv", dtype=str)
        drop = t["inchikey"].astype(str).str[:14].isin(keys)
        replace(
            f"{dst}/spectra_preview.csv",
            lambda p: t[~drop].to_csv(p, index=False),
        )
        out["spectra_preview.csv"] = (int(drop.sum()), len(t))
    return out


def filter_ext(src, dst, keys):
    """GNPS-full has the extlib layout: ext_meta.parquet rows aligned with ext_mz.npy / ext_in.npy"""
    link_copy(src, dst)
    meta = pd.read_parquet(f"{dst}/ext_meta.parquet")
    keep = ~meta.inchikey14.astype(str).str[:14].isin(keys).values
    for f in ("ext_mz.npy", "ext_in.npy"):
        arr = np.load(f"{dst}/{f}", allow_pickle=False)
        assert len(arr) == len(meta), f
        replace(f"{dst}/{f}", lambda p, arr=arr: np.save(p, arr[keep]))
    replace(
        f"{dst}/ext_meta.parquet",
        lambda p: meta[keep].to_parquet(p, index=False),
    )
    return {"ext_meta+ext_mz+ext_in": (int((~keep).sum()), len(meta))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="/var/tmp/casmi_base")
    a = ap.parse_args(argv)
    assert a.tag.isidentifier() and len(a.tag) <= 40, a.tag
    keys, n = a2_keys(a.answers, ("A2", "C3"))
    print(f"A2+C3 molecules {n}, keys {len(keys)}")
    inn = f"{a.base}/in"
    for ds, fn in ((MB, filter_mb), (GN, filter_ext)):
        for f, (d, t) in fn(
            f"{inn}/{ds}", f"{inn}/{ds}_{a.tag}", keys
        ).items():
            print(f"{ds}_{a.tag}/{f}: dropped {d} of {t}")
    open(f"{inn}/{GN}_{a.tag}/CV2LIB_BUILT", "w").write(
        f"{n} molecules, {len(keys)} keys\n"
    )


if __name__ == "__main__":
    main()
