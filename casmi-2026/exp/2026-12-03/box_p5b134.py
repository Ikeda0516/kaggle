"""Run the p5b134 notebook end to end in the box on one CV set (12-03).

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib, CUDA_VISIBLE_DEVICES):
    python exp/2026-12-03/box_p5b134.py NB_DIR SET HOURS

NB_DIR holds the notebook and kernel-metadata.json (tools/p5b134.py
build). The inputs are mounted as the screening does (casmi.allnb: the
three spectral libraries filtered for the set); the box has no keys and
no network. Out: /var/tmp/casmi_base/allnb/own/p5b134@SET/{fused,p5d1,
b134}.csv and the log.
"""

import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, "tools")

from casmi import allnb  # noqa: E402

allnb.QUOTA_GB = 40  # the chain and b134 in one box


def main():
    """Run and export."""
    nb_dir, s, hours = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    meta_k = json.loads((nb_dir / "kernel-metadata.json").read_text())
    meta = dict(
        ref=meta_k["id"],
        data=meta_k["dataset_sources"],
        kernels=meta_k.get("kernel_sources", []),
        models=meta_k.get("model_sources", []),
    )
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
    name = f"own_p5b134_{s}"
    d = base / "run" / name
    # Not "allnb_*": the screening's tidy() would wipe a run without a
    # claim. Our own directory, removed here before each run.
    if d.exists() and not d.is_symlink():
        import subprocess

        subprocess.run(["chmod", "-R", "u+rwX", str(d)], check=False)
        subprocess.run(["rm", "-rf", "--one-file-system", str(d)],
                       check=False)
    (d / "work").mkdir(parents=True)
    shutil.copyfile(next(nb_dir.glob("*.ipynb")), d / "work/nb.ipynb")
    out = base / "allnb/own" / f"p5b134@{s}"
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
