"""12-12 H-OWN3 (PLAN.md): work_sim10k_box = work_sim10k_strict without the four box sets' answer structures: every spectrum of them (real or
simulated) gets adduct -1 (tools/fpmodel.Data drops it from training and validation) and cv/excl_keys.txt keeps them out of the negatives
(tools/fprank.allowed_rows). All other files are hard links, so the rows stay aligned. DL-BoxII, cwd ~/casmi, PYTHONPATH as own3.sh.
  $PY exp/2026-12-12/build_boxclean.py"""

import os
import shutil
import sys
from pathlib import Path

import numpy as np

K = Path.home() / "kg/casmi"
SRC, DST = K / "work_sim10k_strict", K / "work_sim10k_box"
SETS = ("np2b2f", "np3", "nk2f", "nkf")


def drop(meta, keys, bad):
    """meta: {name: array}; keys: the structure rows' keys. -> (meta with adduct -1 on the spectra of `bad`, how many)"""
    hit = np.isin(np.asarray(keys).astype(str), sorted(bad))[meta["struct"]]
    ad = meta["adduct"].copy()
    ad[hit] = -1
    return {**meta, "adduct": ad}, int(hit.sum())


def main():
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09"]
    import pandas as pd  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    bad = {str(k) for s in SETS for k in answers_of(s).values()}
    DST.mkdir(exist_ok=False)
    for d in ("cv", "pool", "fp"):
        (DST / d).mkdir()
    for f in ("structs.parquet", "fp_morgan2.npy", "specs64.npz"):
        os.link(SRC / f, DST / f)
    for d in ("cv", "pool"):
        for f in (SRC / d).iterdir():
            os.link(f, DST / d / f.name)
    g = K / "work_p10k/graphs.npz"
    if g.exists():
        os.link(g, DST / "graphs.npz")
    keys = pd.read_parquet(SRC / "structs.parquet", columns=["ik14c"]).ik14c.to_numpy(dtype=str)
    z = np.load(SRC / "train_meta.npz")
    meta, n = drop({k: z[k] for k in z.files}, keys, bad)
    np.savez(DST / "train_meta.npz", **meta)
    (DST / "cv/excl_keys.txt").write_text("\n".join(sorted(bad)) + "\n")
    shutil.copyfile(__file__, DST / "built_by.py")
    print("answers", len(bad), "| in the structure table", int(np.isin(keys, sorted(bad)).sum()), "| spectra dropped", n)


if __name__ == "__main__":
    main()
