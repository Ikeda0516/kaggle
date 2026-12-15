"""12-06: exp/2026-12-06/allnb_add.py adds the new census representatives to the ALLNB plan."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("allnb_add", ROOT / "exp/2026-12-06/allnb_add.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_delta(p, rows):
    head = "tag\tref\tfamily\tinputs\tnew_ds\n"
    p.write_text(head + "".join(f"{t}\t{r}\t{f}\t{i}\t\n" for t, r, f, i in rows))


def test_new_ids_follow_the_plan_and_keep_inputs(tmp_path):
    A = load()
    nbdir = tmp_path / "census_nb"
    for ref in ("u1/n1", "u2/n2"):
        d = nbdir / ref.replace("/", "__")
        d.mkdir(parents=True)
        (d / "x.ipynb").write_text(json.dumps({"cells": [], "nbformat": 4, "nbformat_minor": 5, "metadata": {}}))
    delta = tmp_path / "delta.tsv"
    write_delta(delta, [("a", "u1/n1", 7, "o/d1;o/d2|k/k1|"), ("b", "u2/n2", 9, "o/d3||m/m1")])
    old = tmp_path / "plan.tsv"
    old.write_text("a001\tx/y\nd004\tz/w\n")
    out = tmp_path / "out"
    lines = A.build(delta, nbdir, old, out)
    assert lines == ["d005\tu1/n1\n", "d006\tu2/n2\n"]
    meta = json.loads((out / "nb/d005/meta.json").read_text())
    assert meta == dict(ref="u1/n1", data=["o/d1", "o/d2"], kernels=["k/k1"], models=[], family=7)
    assert json.loads((out / "nb/d006/meta.json").read_text())["models"] == ["m/m1"]
    assert (out / "nb/d005/nb.ipynb").is_file()


def test_a_ref_already_in_the_plan_or_without_text_is_skipped(tmp_path):
    A = load()
    nbdir = tmp_path / "census_nb"
    (nbdir / "u1__n1").mkdir(parents=True)
    (nbdir / "u1__n1" / "x.ipynb").write_text("{}")
    delta = tmp_path / "delta.tsv"
    write_delta(delta, [("a", "x/y", 1, "||"), ("a", "u9/none", 2, "||"), ("a", "u1/n1", 3, "||")])
    old = tmp_path / "plan.tsv"
    old.write_text("a001\tX/Y\n")
    lines = A.build(delta, nbdir, old, tmp_path / "out")
    assert lines == ["d001\tu1/n1\n"]


def test_a_script_becomes_one_cell(tmp_path):
    A = load()
    nbdir = tmp_path / "census_nb"
    (nbdir / "u1__s1").mkdir(parents=True)
    (nbdir / "u1__s1" / "s1.py").write_text("print(1)\n")
    delta = tmp_path / "delta.tsv"
    write_delta(delta, [("a", "u1/s1", 3, "||")])
    old = tmp_path / "plan.tsv"
    old.write_text("")
    assert A.build(delta, nbdir, old, tmp_path / "out") == ["d001\tu1/s1\n"]
    nb = json.loads((tmp_path / "out/nb/d001/nb.ipynb").read_text())
    assert [c["source"] for c in nb["cells"]] == ["print(1)\n"]
