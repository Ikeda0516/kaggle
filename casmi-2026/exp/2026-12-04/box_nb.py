"""H-SAMEENV (PLAN.md 12-04 10:57): one notebook end to end in the box.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib, CUDA_VISIBLE_DEVICES):
    python exp/2026-12-04/box_nb.py NB_DIR SET HOURS TAG

NB_DIR holds the notebook and kernel-metadata.json. The inputs are
mounted as casmi.allnb does for the set (the spectral libraries filtered
for it; no keys, no network). Out: /var/tmp/casmi_base/allnb/own/
TAG@SET/ with submission.csv and, when the notebook wrote them,
submission_p5d1.csv and submission_before_post.csv, plus log.txt and
seconds.json. The run directory is removed after the export.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "tools")

from casmi import allnb  # noqa: E402

allnb.QUOTA_GB = 40


def wipe(d):
    """Remove a run directory of ours."""
    if d.exists() and not d.is_symlink():
        subprocess.run(["chmod", "-R", "u+rwX", str(d)], check=False)
        subprocess.run(["rm", "-rf", "--one-file-system", str(d)],
                       check=False)


def main():
    """Run, export, clean."""
    nb_dir, s, hours, tag = (Path(sys.argv[1]), sys.argv[2],
                             int(sys.argv[3]), sys.argv[4])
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
    d = base / "run" / f"own_{tag}_{s}"
    wipe(d)
    (d / "work").mkdir(parents=True)
    nbs = sorted(nb_dir.glob("*.ipynb"))
    (d / "work/nb.ipynb").write_bytes(nbs[0].read_bytes())
    out = base / "allnb/own" / f"{tag}@{s}"
    out.mkdir(parents=True, exist_ok=True)
    comp = f"{s}_comp:/kaggle/input/competitions/{allnb.COMP}"
    t0 = time.time()
    rc = r.box(d.name, [comp, *m["mounts"]], hours, out / "log.txt",
               lambda: None)
    sec = round(time.time() - t0)
    print("rc", rc, "seconds", sec, flush=True)
    (out / "seconds.json").write_text(json.dumps(dict(rc=rc, seconds=sec)))
    import dbox_export

    # 12-04 H-ENDGAME: the chain's scored candidates too (the P5 drop and
    # the fusion of the variants are then measured without running again)
    for fname, most in (("submission.csv", 20 << 20),
                        ("submission_p5d1.csv", 20 << 20),
                        ("submission_before_post.csv", 20 << 20),
                        ("neural_ours.parquet", 400 << 20),
                        # 12-06 H-P5FUSE: tools/dualfuse.py's files
                        ("submission_a.csv", 20 << 20),
                        ("submission_b.csv", 20 << 20),
                        ("own_dual_status.txt", 1 << 20),
                        ("own_post_status.txt", 1 << 20),
                        # 12-11 H-TUNE: exp/2026-12-11/neondump.py's dump
                        ("neon17_dump.json", 80 << 20),
                        ("neon17_e160_12arch_fdb_audit.json", 1 << 20)):
        try:
            dbox_export.export(str(d / "work"), fname, str(out / fname),
                               most)
            print(fname, "exported", flush=True)
        except Exception as e:  # noqa: BLE001
            print(fname, "missing", repr(e)[:200], flush=True)
    # 12-05 H-TAILCUT: the snapshots of exp/2026-12-05/snapnb.py, when present
    import re

    try:
        names = sorted(n for n in __import__("os").listdir(d / "work")
                       if re.fullmatch(r"snap_c\d{2,3}\.csv", n))[:80]
    except OSError:
        names = []
    for fname in names:
        try:
            dbox_export.export(str(d / "work"), fname, str(out / fname),
                               20 << 20)
        except Exception as e:  # noqa: BLE001
            print(fname, "missing", repr(e)[:200], flush=True)
    print("snapshots exported", len(names), flush=True)
    wipe(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
