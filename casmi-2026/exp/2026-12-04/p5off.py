"""H-ENDGAME E2 (PLAN.md 12-04): tools/p5drop.apply on a box run's list.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools):
    python exp/2026-12-04/p5off.py TAG SET [OURS_TAG]

Reads own/TAG@SET/submission.csv and own/OURS_TAG@SET/neural_ours.parquet
(OURS_TAG defaults to TAG: the variants share the cells that write it),
writes own/TAGP5@SET/submission.csv. Both inputs are untrusted outputs of
public notebooks: the work is done by a child process with limits, as the
screening reads submissions. The same cell as tools/mknb.py's "p5drop".
"""

import resource
import subprocess
import sys
from pathlib import Path

OWN = Path("/var/tmp/casmi_base/allnb/own")


def child(sub_path, ours_path, out_path):
    """Apply the drop (runs with limits)."""
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (1800, 1810))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    import pandas as pd

    import p5drop

    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    ours = pd.read_parquet(ours_path, columns=["molecule_id", "smiles"])
    ours["smiles"] = ours.smiles.astype(str)
    out = p5drop.apply(sub[["molecule_id", "smiles"]], ours)
    tmp = Path(str(out_path) + ".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(out_path)
    changed = int((out.smiles.values != sub.smiles.values).sum())
    print(f"{out_path}: {len(out)} molecules, {changed} lists changed")


def main():
    """Check the paths and run the child."""
    if sys.argv[1] == "--child":
        child(*sys.argv[2:5])
        return 0
    tag, s = sys.argv[1], sys.argv[2]
    ours_tag = sys.argv[3] if len(sys.argv) > 3 else tag
    sub = OWN / f"{tag}@{s}" / "submission.csv"
    if not sub.is_file():  # a run of the screening's deep lane (n520)
        sub = OWN.parent / "subs" / f"{tag}@{s}.csv"
    ours = OWN / f"{ours_tag}@{s}" / "neural_ours.parquet"
    for f in (sub, ours):
        if not f.is_file() or f.is_symlink():
            raise SystemExit(f"missing: {f}")
    out = OWN / f"{tag}P5@{s}"
    out.mkdir(exist_ok=True)
    cmd = [sys.executable, __file__, "--child", str(sub), str(ours),
           str(out / "submission.csv")]
    return subprocess.run(cmd, timeout=1900).returncode


if __name__ == "__main__":
    sys.exit(main())
