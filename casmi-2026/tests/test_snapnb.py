"""H-TAILCUT (PLAN.md 12-05): exp/2026-12-05/snapnb.py."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "snapnb", ROOT / "exp/2026-12-05/snapnb.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def nb_of(kinds):
    return dict(nbformat=4, nbformat_minor=4, metadata={}, cells=[
        dict(id=f"c{i}", cell_type=k, metadata={}, source=f"x{i} = {i}\n",
             **({"outputs": [], "execution_count": None} if k == "code"
                else {}))
        for i, k in enumerate(kinds)])


def test_a_snapshot_follows_each_code_cell_from_start_and_nothing_else_moves():
    nb = nb_of(["markdown", "code", "code", "markdown", "code"])
    out = S.build(nb, start=2)
    src = ["".join(c["source"]) if isinstance(c["source"], list)
           else c["source"] for c in out["cells"]]
    orig = [c for c in out["cells"] if not str(c.get("id", "")).startswith(
        "casmisnap")]
    assert [c["source"] for c in orig] == [c["source"] for c in nb["cells"]]
    snaps = [s for s in src if "_casmi_snap(" in s]
    assert len(snaps) == 2  # after cell 2 and cell 4 (cell 1 < start)
    assert "_casmi_snap(2)" in src[3] and "_casmi_snap(4)" in src[6]
    assert len({c.get("id") for c in out["cells"]}) == len(out["cells"])
    assert nb["cells"][2]["source"] == "x2 = 2\n"  # the input is untouched


def test_the_cell_copies_only_when_the_file_changed(tmp_path):
    out = S.build(nb_of(["code", "code", "code"]), start=0,
                  work=str(tmp_path))
    cells = ["".join(c["source"]) for c in out["cells"]
             if str(c.get("id", "")).startswith("casmisnap")]
    g = {}
    exec(compile(cells[0], "c0", "exec"), g)  # no file yet: nothing
    assert not list(tmp_path.glob("snap_*"))
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nm1,a\n")
    exec(compile(cells[1], "c1", "exec"), g)
    exec(compile(cells[2], "c2", "exec"), g)  # unchanged: no new copy
    assert sorted(p.name for p in tmp_path.glob("snap_*")) == ["snap_c01.csv"]
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nm1,b\n")
    exec(compile(cells[2], "c2", "exec"), g)
    assert (tmp_path / "snap_c02.csv").read_text().endswith("m1,b\n")


def test_the_cell_never_raises_and_never_touches_other_names(tmp_path):
    out = S.build(nb_of(["code"]), start=0, work=str(tmp_path / "missing"))
    cell = "".join(out["cells"][1]["source"])
    g = dict(_p=1, _d=2, _os=3, os=4, shutil=5, hashlib=6, e=7, f=8, idx=9)
    before = dict(g)
    exec(compile(cell, "c", "exec"), g)
    assert all(g[k] == v for k, v in before.items())
    assert {k for k in g if k not in before} <= {"_casmi_snap",
                                                "_casmi_snap_last",
                                                "__builtins__"}
    (tmp_path / "w").mkdir()
    (tmp_path / "w/submission.csv").mkdir()  # unreadable as a file
    out = S.build(nb_of(["code"]), start=0, work=str(tmp_path / "w"))
    exec(compile("".join(out["cells"][1]["source"]), "c", "exec"), {})


def test_main_writes_the_notebook_and_the_metadata(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "a.ipynb").write_text(json.dumps(nb_of(["code"] * 12)))
    (base / "kernel-metadata.json").write_text(json.dumps(
        dict(id="u/a", dataset_sources=["d/x"], code_file="a.ipynb")))
    S.main([str(base), str(tmp_path / "out"), "10"])
    nbs = list((tmp_path / "out").glob("*.ipynb"))
    assert len(nbs) == 1
    cells = json.loads(nbs[0].read_text())["cells"]
    assert len(cells) == 14
    meta = json.loads((tmp_path / "out/kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["d/x"]
