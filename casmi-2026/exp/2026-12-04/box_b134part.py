"""Run only the b134 part of the p5b134 notebook in the box (12-04).

The whole notebook in the box (exp/2026-12-03/box_p5b134.py) spent 5.85 h on
the chain (np2b2f, a shared GPU) and hit the box's 6 h before b134 began.
Here the chain's outputs of that run stand in for the chain: the notebook
is a first cell (NB_T0) and the last two cells of the p5b134 notebook
(b134 in its own process; the fusion). Same mounts as the full run.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib, CUDA_VISIBLE_DEVICES):
    python exp/2026-12-04/box_b134part.py NB_DIR SET CHAIN_WORK HOURS
Out: /var/tmp/casmi_base/allnb/own/b134part@SET/{fused,p5d1,b134}.csv,
b134_log.txt, nb_out.ipynb, log.txt.
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "tools")

from casmi import allnb  # noqa: E402

allnb.QUOTA_GB = 40


def main():
    """Run and export."""
    nb_dir, s = Path(sys.argv[1]), sys.argv[2]
    chain, hours = Path(sys.argv[3]), int(sys.argv[4])
    meta_k = json.loads((nb_dir / "kernel-metadata.json").read_text())
    meta = dict(ref=meta_k["id"], data=meta_k["dataset_sources"],
                kernels=meta_k.get("kernel_sources", []),
                models=meta_k.get("model_sources", []))
    base = Path("/var/tmp/casmi_base")
    r = allnb.Runner(
        base / "allnb", base, Path.home() / "kg/casmi/work/chain",
        Path("oof"), __import__("os").environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    sub = {d: d + x for d, x in allnb.SETS[s][1].items()}
    m = allnb.mounts(meta, base / "in", sub, allnb.LIBS, allnb.KNOWN)
    print("leak", m["leak"], "missing", m["missing"], flush=True)
    if m["missing"]:
        return 2
    name = f"own_b134part_{s}"
    d = base / "run" / name
    if d.exists() and not d.is_symlink():
        subprocess.run(["chmod", "-R", "u+rwX", str(d)], check=False)
        subprocess.run(["rm", "-rf", "--one-file-system", str(d)],
                       check=False)
    (d / "work").mkdir(parents=True)
    shutil.copyfile(chain / "submission_p5d1.csv", d / "work/submission.csv")
    for f in ("neural_ours.parquet", "submission_before_post.csv"):
        shutil.copyfile(chain / f, d / "work" / f)
    full = json.loads(next(nb_dir.glob("*.ipynb")).read_text())
    t0cell = dict(cell_type="code", execution_count=None, id="t0",
                  metadata={}, outputs=[],
                  source="import time\nNB_T0 = time.time()\n")
    nb = dict(full, cells=[t0cell, *full["cells"][-2:]])
    (d / "work/nb.ipynb").write_text(json.dumps(nb))
    out = base / "allnb/own" / f"b134part@{s}"
    out.mkdir(parents=True, exist_ok=True)
    comp = f"{s}_comp:/kaggle/input/competitions/{allnb.COMP}"
    t0 = time.time()
    rc = r.box(name, [comp, *m["mounts"]], hours, out / "log.txt",
               lambda: None)
    print("rc", rc, "seconds", round(time.time() - t0), flush=True)
    import dbox_export

    for src, fname, dst in (
        (d / "work", "submission.csv", "fused.csv"),
        (d / "work", "submission_p5d1.csv", "p5d1.csv"),
        (d / "work", "nb_out.ipynb", "nb_out.ipynb"),
        (d / "tmp/b134w", "submission.csv", "b134.csv"),
        (d / "tmp/b134w", "log.txt", "b134_log.txt"),
    ):
        try:
            dbox_export.export(str(src), fname, str(out / dst), 20 << 20)
            print(dst, "exported", flush=True)
        except Exception as e:  # noqa: BLE001
            print(dst, "missing", repr(e)[:200], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
