"""H-TAILCUT (PLAN.md 12-05): a notebook with a snapshot cell after each code cell.

usage: python exp/2026-12-05/snapnb.py BASE_DIR OUT_DIR [START]

BASE_DIR holds one .ipynb and kernel-metadata.json (as box_nb.py wants).
After every code cell whose index is >= START (default 10), a cell copies
/kaggle/working/submission.csv to snap_cNN.csv (NN = the index of the
original cell just run) when its content changed since the last copy.
The snapshot cell never raises and binds only _casmi_snap and
_casmi_snap_last at the top level, so the notebook runs as before. Every
original cell is kept as it was, in order. Tests: tests/test_snapnb.py.
"""

import copy
import json
import sys
from pathlib import Path

WORK = "/kaggle/working"
CELL = '''# ---- CASMI snapshot (H-TAILCUT): submission.csv after cell {idx}, when it changed ----
def _casmi_snap(idx, work={work!r}):
    try:
        import hashlib, os, shutil
        p = os.path.join(work, "submission.csv")
        if not os.path.isfile(p):
            return
        with open(p, "rb") as f:
            d = hashlib.md5(f.read()).hexdigest()
        if d == globals().get("_casmi_snap_last"):
            return
        shutil.copyfile(p, os.path.join(work, "snap_c%02d.csv" % idx))
        globals()["_casmi_snap_last"] = d
    except Exception as e:
        print("snapshot skipped", idx, repr(e)[:200])
_casmi_snap({idx})
'''


def build(nb, start=10, work=WORK):
    """Return a copy of nb with the snapshot cells."""
    out = copy.deepcopy(nb)
    cells = []
    for i, c in enumerate(nb["cells"]):
        cells.append(copy.deepcopy(c))
        if c["cell_type"] == "code" and i >= start:
            cells.append(dict(
                id=f"casmisnap{i:03d}", cell_type="code", metadata={},
                outputs=[], execution_count=None,
                source=CELL.format(idx=i, work=work).splitlines(
                    keepends=True)))
    out["cells"] = cells
    return out


def main(argv):
    """Write OUT_DIR/<name>.ipynb and its kernel-metadata.json."""
    base, out = Path(argv[0]), Path(argv[1])
    start = int(argv[2]) if len(argv) > 2 else 10
    nbs = sorted(base.glob("*.ipynb"))
    if len(nbs) != 1:
        raise SystemExit(f"want one notebook in {base}, found {len(nbs)}")
    out.mkdir(parents=True, exist_ok=True)
    nb = build(json.loads(nbs[0].read_text()), start)
    (out / nbs[0].name).write_text(json.dumps(nb))
    (out / "kernel-metadata.json").write_text(
        (base / "kernel-metadata.json").read_text())
    print("wrote", out / nbs[0].name, len(nb["cells"]), "cells")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
