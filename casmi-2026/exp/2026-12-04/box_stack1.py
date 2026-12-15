"""Run the H-STACK1 cell in the box on the chain's files of a CV set (12-04).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib, CUDA_VISIBLE_DEVICES):
    python exp/2026-12-04/box_stack1.py SET WORKING

WORKING holds what the p5d1 notebook leaves for the set
(submission_before_post.csv, neural_ours.parquet, submission.csv; e.g.
exp/2026-12-04/stack1_check.py's working folder). The notebook is a first
cell (NB_T0) and the cell of tools/stack1nb.py, run by nbconvert in the
box (no keys, no network) with the flat bundle mounted like the Kaggle
dataset. Out: /var/tmp/casmi_base/allnb/own/stack1@SET/{submission.csv,
log.txt}.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "tools")

import stack1nb  # noqa: E402
from casmi import allnb  # noqa: E402


def main():
    """Run and export."""
    s, working = sys.argv[1], Path(sys.argv[2])
    base = Path("/var/tmp/casmi_base")
    r = allnb.Runner(
        base / "allnb", base, Path.home() / "kg/casmi/work/chain",
        Path("oof"), __import__("os").environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    name = f"own_stack1_{s}"
    d = base / "run" / name
    if d.exists() and not d.is_symlink():
        subprocess.run(["chmod", "-R", "u+rwX", str(d)], check=False)
        subprocess.run(["rm", "-rf", "--one-file-system", str(d)],
                       check=False)
    (d / "work").mkdir(parents=True)
    for f in ("submission_before_post.csv", "neural_ours.parquet",
              "submission.csv"):
        shutil.copyfile(working / f, d / "work" / f)
    nb = dict(
        cells=[
            dict(cell_type="code", execution_count=None, id="t0",
                 metadata={}, outputs=[],
                 source="import time\nNB_T0 = time.time()\n"),
            dict(cell_type="code", execution_count=None, id="s1",
                 metadata={}, outputs=[], source=stack1nb.cell()),
        ],
        metadata=dict(kernelspec=dict(name="python3", language="python",
                                      display_name="Python 3")),
        nbformat=4, nbformat_minor=5,
    )
    (d / "work/nb.ipynb").write_text(json.dumps(nb))
    mounts = [
        f"{s}_comp:/kaggle/input/competitions/{allnb.COMP}",
        "stack1_bundle:/kaggle/input/datasets/ikeda0516/casmi-stack1",
    ]
    out = base / "allnb/own" / f"stack1@{s}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rc = r.box(name, mounts, 1, out / "log.txt", lambda: None)
    print("rc", rc, "seconds", round(time.time() - t0), flush=True)
    import dbox_export

    for fname, dst in (("submission.csv", "submission.csv"),
                       ("nb_out.ipynb", "nb_out.ipynb")):
        try:
            dbox_export.export(str(d / "work"), fname, str(out / dst),
                               20 << 20)
            print(dst, "exported", flush=True)
        except Exception as e:  # noqa: BLE001
            print(dst, "missing", repr(e)[:200], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
