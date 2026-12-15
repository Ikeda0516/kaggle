"""12-08 H-MULTIFAM (PLAN.md, EXP-168): run the notebook's re-rank cell (tools/mfnb.py) in the box on n523snap's files of a CV set.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools, CUDA_VISIBLE_DEVICES):
    python exp/2026-12-08/box_mf.py SET [BUNDLE [OUTTAG [CELL.py]]]   (defaults mf_bundle, n523mf; 12-08 the all-data bundle: mf_bundle_all n523mfall)
CELL.py (12-08 19:10): the cell as pushed (the last cell of kpush/casmi-own-n523-mf*.ipynb). Without it the cell is built from the repo
(tools/mfnb.cell()), whose embedded multifam.py must still hash to the bundle's mark, or the cell refuses and n523's list comes back.
The working folder gets own/n523snap@SET's submission.csv, neural_ours.parquet and snap_c*.csv (regular files only); the notebook is
a first cell (NB_T0) and the cell of tools/mfnb.py, run by nbconvert in the box (no keys, no network) with the flat bundle
$B/in/mf_bundle mounted where Kaggle puts the dataset. Out: own/n523mf@SET/{submission.csv, mf_status.json, nb_out.ipynb, log.txt}
(taken out by tools/dbox_export.py). Same pattern as exp/2026-12-04/box_stack1.py.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "tools")

import mfnb  # noqa: E402
from casmi import allnb  # noqa: E402


def cell_source(path=None):
    """Return the cell to run: the file's text (the pushed cell) or the cell built from the repo."""
    return Path(path).read_text(encoding="utf-8") if path else mfnb.cell()


def ran(status):
    """Return True when status is the mf_status.json the cell copies out only after it replaced submission.csv."""
    return bool(status) and "lists_changed" in status and "agree" in status


def main():
    """Run and export."""
    s = sys.argv[1]
    bundle = sys.argv[2] if len(sys.argv) > 2 else "mf_bundle"
    tag = sys.argv[3] if len(sys.argv) > 3 else "n523mf"
    cell = cell_source(sys.argv[4] if len(sys.argv) > 4 else None)
    base = Path("/var/tmp/casmi_base")
    src = base / "allnb/own" / f"n523snap@{s}"
    r = allnb.Runner(base / "allnb", base, Path.home() / "kg/casmi/work/chain", Path("oof"),
                     os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    name = f"own_{tag}_{s}"
    d = base / "run" / name
    if d.exists() and not d.is_symlink():
        subprocess.run(["chmod", "-R", "u+rwX", str(d)], check=False)
        subprocess.run(["rm", "-rf", "--one-file-system", str(d)], check=False)
    (d / "work").mkdir(parents=True)
    files = ["submission.csv", "neural_ours.parquet"] + sorted(p.name for p in src.glob("snap_c*.csv"))
    for f in files:
        p = src / f
        if p.is_symlink() or not p.is_file():
            raise SystemExit(f"not a plain file: {p}")
        shutil.copyfile(p, d / "work" / f)
    nb = dict(cells=[dict(cell_type="code", execution_count=None, id="t0", metadata={}, outputs=[],
                          source="import time\nNB_T0 = time.time()\n"),
                     dict(cell_type="code", execution_count=None, id="mf", metadata={}, outputs=[], source=cell)],
              metadata=dict(kernelspec=dict(name="python3", language="python", display_name="Python 3")),
              nbformat=4, nbformat_minor=5)
    (d / "work/nb.ipynb").write_text(json.dumps(nb))
    out = base / "allnb/own" / f"{tag}@{s}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rc = r.box(name, [f"{bundle}:/kaggle/input/datasets/ikeda0516/casmi-mf"], 1, out / "log.txt", lambda: None)
    print(s, "rc", rc, "seconds", round(time.time() - t0), "files", len(files), flush=True)
    import dbox_export

    for fname in ("submission.csv", "mf_status.json", "nb_out.ipynb"):
        try:
            dbox_export.export(str(d / "work"), fname, str(out / fname), 20 << 20)
        except Exception as e:  # noqa: BLE001
            print(fname, "missing", repr(e)[:200], flush=True)
    st = out / "mf_status.json"
    ok = st.exists() and ran(json.loads(st.read_text()))
    print("re-ranked by the ensemble" if ok else "NOT RE-RANKED: the cell refused or failed, the list is n523's", flush=True)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
