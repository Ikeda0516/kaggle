"""12-12 H-NET4: a finished package with its netprop cell replaced by the netlib cell (tools/mknb.py), nothing else changed.
  python exp/2026-12-12/swapnet.py SRC_SLUG NEW_SLUG      (K/work/kpush/SRC_SLUG -> K/work/kpush/NEW_SLUG)"""

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import mknb as M  # noqa: E402

K = Path("/home/yuma/kg/casmi/work/kpush")


def swap(nb):
    at = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "H-NET3, the test's own spectral network" in "".join(c["source"])]
    assert len(at) == 1, at
    cell = M.netlib_cell()
    ast.parse(cell)
    old = nb["cells"][at[0]]["source"]
    nb["cells"][at[0]]["source"] = cell if isinstance(old, str) else cell.splitlines(keepends=True)
    return at[0]


def main():
    src, new = sys.argv[1:3]
    raw = (K / src / f"{src}.ipynb").read_text()
    nb = json.loads(raw)
    i = swap(nb)
    (K / new).mkdir(exist_ok=False)
    out = K / new / f"{new}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=None if "\n" not in raw.strip() else 1))
    meta = json.loads((K / src / "kernel-metadata.json").read_text().replace(src, new))
    (K / new / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    a, b = json.loads(raw)["cells"], json.loads(out.read_text())["cells"]
    print("cells", len(a), len(b), "changed", [j for j, (x, y) in enumerate(zip(a, b, strict=True)) if x != y], "at", i, "bytes", out.stat().st_size, "limit", 1 << 20)
    print(meta["id"], meta["title"], len(meta["dataset_sources"]), "data", meta.get("machine_shape"))


if __name__ == "__main__":
    main()
