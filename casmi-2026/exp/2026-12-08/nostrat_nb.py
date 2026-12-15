"""H-NOSTRAT (PLAN.md 12-08): a public notebook with its STRAT cell off.

usage: python exp/2026-12-08/nostrat_nb.py BASE_DIR OUT_DIR SLUG TITLE [USER]

BASE_DIR holds one .ipynb and its kernel-metadata.json (kaggle kernels
pull -m). The one code line "STRAT_ON = True" (it must occur exactly once,
at the start of a line of a code cell) becomes "STRAT_ON = False"; every
other byte of every cell is kept. The metadata keeps the base's inputs,
GPU, image and machine; the kernel is private, without internet, under
USER (default ikeda0516) with the given slug and title (Kaggle names the
kernel from the title, so they must agree). Nothing is pushed or run.
Tests: tests/test_nostrat_nb.py.
"""

import json
import sys
from pathlib import Path

OLD = "STRAT_ON = True"
NEW = ("STRAT_ON = False  # CASMI own (H-NOSTRAT 12-08): STRAT off, "
       "every other line unchanged")
KEEP = ("language", "kernel_type", "enable_gpu", "enable_tpu", "keywords",
        "dataset_sources", "kernel_sources", "competition_sources",
        "model_sources", "docker_image", "machine_shape")


def lines_of(src):
    return list(src) if isinstance(src, list) else src.splitlines(True)


def build(base, out, slug, title, user="ikeda0516"):
    """Write OUT/<slug>.ipynb and OUT/kernel-metadata.json."""
    base, out = Path(base), Path(out)
    nbs = sorted(base.glob("*.ipynb"))
    if len(nbs) != 1:
        raise SystemExit(f"{base}: want one notebook, found {len(nbs)}")
    nb = json.loads(nbs[0].read_text())
    hits = [(i, j) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
            for j, l in enumerate(lines_of(c["source"]))
            if l.rstrip("\n") == OLD]
    if len(hits) != 1:
        raise SystemExit(f"want exactly one line '{OLD}', found {len(hits)}")
    i, j = hits[0]
    cell = nb["cells"][i]
    lines = lines_of(cell["source"])
    end = "\n" if lines[j].endswith("\n") else ""
    lines[j] = NEW + end
    cell["source"] = lines if isinstance(cell["source"], list) else "".join(lines)
    meta = json.loads((base / "kernel-metadata.json").read_text())
    new = {k: meta[k] for k in KEEP if k in meta}
    new.update(id=f"{user}/{slug}", title=title, code_file=f"{slug}.ipynb",
               is_private=True, enable_internet=False)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps(new, indent=1))
    return i, j


if __name__ == "__main__":
    a = sys.argv[1:]
    print("changed cell, line:", build(*a))
