"""Parity (12-11): the Kaggle cell (netprop_cell.run) on the box inputs gives the lists H-NET3 was judged on.

  $PY exp/2026-12-11/netprop_parity.py NETPROP_DIR NEGLIB.parquet      (DL-BoxII)
"""
import sys
import tempfile
from pathlib import Path

import netprop as N
import netprop_cell as C
from neglib import EX, GN, MB, SUFFIX

BASE = Path("/var/tmp/casmi_base")
RULE = (0.8, 2.0, 5, 1, False)


def main():
    import sameenv as E  # noqa: PLC0415

    out_dir, table = Path(sys.argv[1]), Path(sys.argv[2])
    sh = N.shields(table)
    bad_total = 0
    for s in N.BOX:
        sets = N.load_sets(out_dir, (s,))
        d = sets[s]
        shield = {(s, m): v[0] for m, v in sh[s].items()}
        want = N.new_lists(sets, RULE, shield=shield, sim_key="sim6", whole=True)
        suf = SUFFIX[s]
        libs = dict(train=BASE / "in" / f"{s}_comp" / "train.parquet",
                    mb=BASE / "in" / (MB + suf[MB]) / "spectra.parquet",
                    gnps=BASE / "in" / (GN + suf[GN]), extlib=BASE / "in" / (EX + suf[EX]))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub.csv"
            info = C.run(E.sources(s)["s531neon"], BASE / "in" / f"{s}_comp" / "test.parquet", libs, out, mols=d["mols"])
            got = E.key_lists(out, d["mols"])
        bad = [m for m in d["mols"] if got.get(m, []) != want[(s, m)]]
        sh_box = sum(1 for m in d["mols"] if shield.get((s, m)))
        print(s, info, "| box shielded", sh_box, "| lists that differ:", len(bad), bad[:3], flush=True)
        bad_total += len(bad)
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main())
