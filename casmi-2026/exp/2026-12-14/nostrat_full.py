#!/usr/bin/env python3
"""12-13 H-NOSTRATFULL (PLAN.md): the s531 lineage without STRAT and without the neural rank-1 swap, everything else byte for byte.

usage: python3 exp/2026-12-14/nostrat_full.py SRC_DIR SLUG OUT_DIR     (SRC_DIR: one .ipynb + kernel-metadata.json; OUT_DIR must not exist)
Two edits: the one line "STRAT_ON = True" becomes False, and the one code cell that defines C2_ARM (the swap) is removed. Nothing else may
read a name that only that cell defines at top level (checked). Tests: tests/test_nostrat_full.py."""
import ast
import copy
import json
import sys
from pathlib import Path

STRAT = "STRAT_ON = True\n"
SWAP = "\nC2_ARM = 'a'\n"


def text(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def names_set(src):
    out = set()
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
        else:
            out |= {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
    return out


def names_used(src):
    t = ast.parse(src)
    return {x.id for x in ast.walk(t) if isinstance(x, ast.Name)} | {x.value for x in ast.walk(t) if isinstance(x, ast.Constant) and isinstance(x.value, str)}


def patch(nb):
    nb = copy.deepcopy(nb)
    code = [i for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
    st = [i for i in code if STRAT in text(nb["cells"][i])]
    sw = [i for i in code if SWAP in text(nb["cells"][i])]
    if len(st) != 1 or text(nb["cells"][st[0]]).count(STRAT) != 1:
        raise ValueError(f"STRAT switch found in {len(st)} cells")
    if len(sw) != 1:
        raise ValueError(f"swap cell found {len(sw)} times")
    own = names_set(text(nb["cells"][sw[0]]))
    for i in code:
        if i > sw[0]:
            hit = {n for n in own & names_used(text(nb["cells"][i])) if n not in names_set(text(nb["cells"][i]))}
            if hit:
                raise ValueError(f"cell {i} uses names of the swap cell: {sorted(hit)[:5]}")
    s = text(nb["cells"][st[0]]).replace(STRAT, "STRAT_ON = False  # CASMI own (H-NOSTRATFULL 12-13): STRAT off\n")
    nb["cells"][st[0]]["source"] = s.splitlines(keepends=True)
    del nb["cells"][sw[0]]
    return nb


def main(argv):
    src, slug, out = Path(argv[1]), argv[2], Path(argv[3])
    if out.exists():
        sys.exit(f"{out} exists")
    ips = sorted(src.glob("*.ipynb"))
    if len(ips) != 1:
        sys.exit(f"{src}: {len(ips)} notebooks")
    nb = patch(json.loads(ips[0].read_text()))
    md = json.loads((src / "kernel-metadata.json").read_text())
    md.pop("id_no", None)
    md.update(id=f"ikeda0516/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True, enable_internet=False)
    out.mkdir(parents=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb))
    (out / "kernel-metadata.json").write_text(json.dumps(md, indent=1))
    print("wrote", out, len(nb["cells"]), "cells", (out / f"{slug}.ipynb").stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv)
