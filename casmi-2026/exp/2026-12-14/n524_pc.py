"""12-13 H-N524PC (PLAN.md): the n524 final with the point-cloud cell, put where the s531 final has it (right before the netlib cell).
  python3 exp/2026-12-14/n524_pc.py     then exp/2026-12-14/swap_extd.py and guard.py on the new folder. Nothing is pushed."""
import json
import shutil
from pathlib import Path

W = Path("/home/yuma/kg/casmi/work/kpush")
SRC, FROM, NEW = "casmi-own-n524-neon-extd-netlib-pubex", "casmi-own-s531-neon-pc-extd-netlib-pubex", "casmi-own-n524-neon-pc-extd-netlib-pubex"
PC, NET = "# ---- CASMI own post-processing: the point-cloud forward model", "# ---- CASMI own post-processing: H-NET4"


def at(cells, mark):
    hit = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "".join(c["source"]).startswith(mark)]
    assert len(hit) == 1, (mark, hit)
    return hit[0]


def main():
    d = W / NEW
    assert not d.exists(), d
    src, frm = (json.loads((W / s / f"{s}.ipynb").read_text()) for s in (SRC, FROM))
    cell = frm["cells"][at(frm["cells"], PC)]
    assert not any("".join(c["source"]).startswith(PC) for c in src["cells"])
    src["cells"].insert(at(src["cells"], NET), cell)
    meta = json.loads((W / SRC / "kernel-metadata.json").read_text())
    meta.update(id=meta["id"].replace(SRC, NEW), title=NEW, code_file=f"{NEW}.ipynb", dataset_sources=[*meta["dataset_sources"], "ikeda0516/casmi-pcfwd"])
    shutil.copytree(W / SRC, d, ignore=lambda *_: [f"{SRC}.ipynb"])
    (d / f"{NEW}.ipynb").write_text(json.dumps(src))
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(d, len(src["cells"]), "cells", len(meta["dataset_sources"]), "datasets")


if __name__ == "__main__":
    main()
