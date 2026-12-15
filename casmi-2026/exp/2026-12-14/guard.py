"""12-13 Task 4: a session-time guard for the two own cells that have none (pcfwd 8.5 h, extd 8.85 h). Past it the cell raises inside its own
try, so submission.csv stays as it was. pubex (a few seconds, the last cell) is left without one.
  python3 exp/2026-12-14/guard.py DIR      refuses unless both cells are found once and have no guard yet. Tests: tests/test_guard_cells.py"""
import json
import sys
from pathlib import Path

CELLS = {"pcfwd": ("# ---- CASMI own post-processing: the point-cloud forward model", "try:\n    import glob as _pg", 8.5),
         "extd": ("# ---- CASMI own post-processing: Source D", "try:\n    _msg = run('/kaggle/working', '/kaggle/input')", 8.85)}


def guard(src, hours):
    """the lines put first inside the cell's try"""
    return (f"    import time as _gt\n    _gh = (_gt.time() - float(globals().get('NB_T0', _gt.time()))) / 3600\n"
            f"    assert _gh <= {hours}, f'the session is at {{_gh:.2f}} h'\n")


def patch(cells):
    out = list(cells)
    for name, (mark, at, h) in CELLS.items():
        hit = [i for i, c in enumerate(out) if mark in c and at in c]
        assert len(hit) == 1 and out[hit[0]].count(at) == 1 and "_gh" not in out[hit[0]], (name, hit)
        out[hit[0]] = out[hit[0]].replace(at, at.replace("try:\n", "try:\n" + guard(out[hit[0]], h), 1))
    return out


if __name__ == "__main__":
    f = next(Path(sys.argv[1]).glob("*.ipynb"))
    nb = json.loads(f.read_text())
    idx = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    new = patch(["".join(nb["cells"][i]["source"]) for i in idx])
    for i, s in zip(idx, new, strict=True):
        if "".join(nb["cells"][i]["source"]) != s:
            nb["cells"][i]["source"] = s.splitlines(keepends=True)
            print("cell", i, "guarded")
    f.write_text(json.dumps(nb))
