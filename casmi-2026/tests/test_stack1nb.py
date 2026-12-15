"""tools/stack1nb.py: the p5d1 notebook + the H-STACK1 cell (12-04).

Written before the tool. The cell finds the bundle by its mark file,
runs casmi.lab.onenb in its own process with a deadline, and keeps p5d1
on any failure.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tests"))

import stack1nb  # noqa: E402
from test_onenb import make_bundle, make_inputs  # noqa: E402


def lay_out(tmp_path, out_scale=3.0):
    """A working folder and an input folder holding the bundle."""
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "built", out_scale=out_scale, seed=1)
    inp = tmp_path / "input" / "datasets" / "me" / "casmi-stack1"
    stack1nb.bundle(b / "stack", b / "models", inp)
    comp = tmp_path / "input" / "competitions" / "enveda-x"
    comp.mkdir(parents=True)
    (comp / "test.parquet").write_bytes((w / "test.parquet").read_bytes())
    return w, tmp_path / "input"


def run_cell(w, inp, tmp_path, t0=None, **kw):
    src = stack1nb.cell(working=str(w), input_root=str(inp),
                        scratch=str(tmp_path / "s1"), guard=1.0, **kw)
    g = {"NB_T0": t0 if t0 is not None else time.time()}
    exec(src, g)
    return pd.read_csv(w / "submission.csv")


def test_the_cell_re_ranks(tmp_path):
    w, inp = lay_out(tmp_path)
    before = pd.read_csv(w / "submission.csv")
    after = run_cell(w, inp, tmp_path)
    assert list(after.molecule_id) == list(before.molecule_id)
    assert not after.smiles.eq(before.smiles).all()
    assert (w / "submission_p5d1.csv").exists()


def test_no_bundle_keeps_p5d1(tmp_path):
    w = make_inputs(tmp_path / "working")
    before = (w / "submission.csv").read_text()
    (tmp_path / "input").mkdir()
    run_cell(w, tmp_path / "input", tmp_path)
    assert (w / "submission.csv").read_text() == before


def test_a_failing_re_rank_keeps_p5d1(tmp_path):
    w, inp = lay_out(tmp_path)
    (w / "neural_ours.parquet").unlink()
    before = (w / "submission.csv").read_text()
    run_cell(w, inp, tmp_path)
    assert (w / "submission.csv").read_text() == before


def test_no_time_left_keeps_p5d1(tmp_path):
    w, inp = lay_out(tmp_path)
    before = (w / "submission.csv").read_text()
    run_cell(w, inp, tmp_path, t0=time.time() - 8.95 * 3600)
    assert (w / "submission.csv").read_text() == before


def test_the_notebook_and_its_data(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    nb = dict(cells=[dict(cell_type="code", execution_count=None, id="a",
                          metadata={}, outputs=[], source="print(1)")],
              metadata={}, nbformat=4, nbformat_minor=5)
    (base / "x.ipynb").write_text(json.dumps(nb))
    meta = dict(id="u/x", title="x", code_file="x.ipynb",
                dataset_sources=["a/b"], kernel_sources=["k/s"],
                enable_gpu=True, enable_internet=False)
    (base / "kernel-metadata.json").write_text(json.dumps(meta))
    out = tmp_path / "out"
    stack1nb.build(base, out, "casmi-own-stack1", "ikeda0516/casmi-stack1",
                   user="ikeda0516")
    m = json.loads((out / "kernel-metadata.json").read_text())
    assert m["id"] == "ikeda0516/casmi-own-stack1" and m["is_private"]
    assert m["dataset_sources"] == ["a/b", "ikeda0516/casmi-stack1"]
    cells = json.loads((out / m["code_file"]).read_text())["cells"]
    assert len(cells) == 2 and cells[0]["source"] == "print(1)"
    compile(cells[1]["source"], "cell", "exec")


def test_the_cell_holds_the_code_and_the_bundle_is_flat(tmp_path):
    files = stack1nb.code_files()
    for f in ("src/casmi/__init__.py", "src/casmi/lab/onenb.py",
              "src/casmi/lab/pack.py", "tools/metric.py"):
        assert f in files
    assert repr(files["src/casmi/lab/onenb.py"]) in stack1nb.cell()
    w, inp = lay_out(tmp_path)
    flat = inp / "datasets/me/casmi-stack1"
    assert all(p.is_file() for p in flat.iterdir())


def test_a_run_past_its_time_is_killed_and_p5d1_stays(tmp_path):
    w, inp = lay_out(tmp_path)
    before = (w / "submission.csv").read_text()
    t0 = time.time()
    run_cell(w, inp, tmp_path, most=1.5, need=0.5)
    assert time.time() - t0 < 60
    assert (w / "submission.csv").read_text() == before
    assert not (w / "submission.csv.s1tmp").exists()


def test_the_cell_prefers_the_notebooks_comp(tmp_path):
    w, inp = lay_out(tmp_path)
    comp = tmp_path / "elsewhere"
    comp.mkdir()
    (comp / "test.parquet").write_bytes((w / "test.parquet").read_bytes())
    for f in (inp / "competitions").rglob("test.parquet"):
        f.unlink()
    src = stack1nb.cell(working=str(w), input_root=str(inp),
                        scratch=str(tmp_path / "s1"), guard=1.0)
    before = pd.read_csv(w / "submission.csv")
    exec(src, {"NB_T0": time.time(), "COMP": str(comp)})
    after = pd.read_csv(w / "submission.csv")
    assert not after.smiles.eq(before.smiles).all()
