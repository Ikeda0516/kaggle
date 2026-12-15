"""Tests for exp/2026-12-11/neona.py (H-NEONA, PLAN.md 12-11): insert one cell of a public notebook into ours, after a given cell."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
import neona as N  # noqa: E402


def cell(src, kind="code"):
    return {"cell_type": kind, "source": src, "metadata": {}, "outputs": [], "execution_count": None} if kind == "code" else {
        "cell_type": kind, "source": src, "metadata": {}}


def nb(cells):
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def test_insert_after_anchor():
    ours = nb([cell("a"), cell("swap"), cell("check"), cell("post")])
    pub = nb([cell("a"), cell("swap"), cell("NEON"), cell("check")])
    out = N.insert(ours, pub, pub_index=2)
    assert [c["source"] for c in out["cells"]] == ["a", "swap", "NEON", "check", "post"]
    assert [c["source"] for c in ours["cells"]] == ["a", "swap", "check", "post"]  # input untouched


def test_anchor_is_the_cell_before_in_the_public_notebook_by_text():
    ours = nb([cell(["x\n", "y"]), cell("z")])
    pub = nb([cell("x\ny"), cell("NEW")])
    out = N.insert(ours, pub, pub_index=1)
    assert [N.text(c) for c in out["cells"]] == ["x\ny", "NEW", "z"]


def test_refuses_missing_or_ambiguous_anchor():
    pub = nb([cell("swap"), cell("NEON")])
    with pytest.raises(ValueError):
        N.insert(nb([cell("other")]), pub, pub_index=1)
    with pytest.raises(ValueError):
        N.insert(nb([cell("swap"), cell("swap")]), pub, pub_index=1)


def test_refuses_a_cell_already_present():
    pub = nb([cell("swap"), cell("NEON")])
    with pytest.raises(ValueError):
        N.insert(nb([cell("swap"), cell("NEON")]), pub, pub_index=1)


def test_inserted_code_cell_has_no_outputs():
    c = cell("NEON")
    c["outputs"] = [{"output_type": "stream", "text": "old"}]
    c["execution_count"] = 7
    out = N.insert(nb([cell("swap")]), nb([cell("swap"), c]), pub_index=1)
    assert out["cells"][1]["outputs"] == [] and out["cells"][1]["execution_count"] is None


def test_metadata_adds_sources_and_renames():
    ours = {"id": "u/old", "title": "old", "code_file": "old.ipynb", "dataset_sources": ["a/x", "b/y"], "kernel_sources": ["k/1"],
            "is_private": True, "enable_internet": False}
    pub = {"dataset_sources": ["a/x", "c/z"], "kernel_sources": ["k/1", "k/2"]}
    out = N.metadata(ours, pub, "u", "casmi-own-new")
    assert out["id"] == "u/casmi-own-new" and out["title"] == "casmi-own-new" and out["code_file"] == "casmi-own-new.ipynb"
    assert out["dataset_sources"] == ["a/x", "b/y", "c/z"] and out["kernel_sources"] == ["k/1", "k/2"]
    assert out["is_private"] is True and out["enable_internet"] is False
    assert ours["dataset_sources"] == ["a/x", "b/y"]


def test_main_writes_dir(tmp_path):
    od, pd_ = tmp_path / "ours", tmp_path / "pub"
    od.mkdir(), pd_.mkdir()
    (od / "o.ipynb").write_text(json.dumps(nb([cell("swap"), cell("post")])))
    (od / "kernel-metadata.json").write_text(json.dumps({"id": "u/o", "title": "o", "code_file": "o.ipynb", "dataset_sources": [],
                                                          "is_private": True}))
    (pd_ / "p.ipynb").write_text(json.dumps(nb([cell("swap"), cell("NEON")])))
    (pd_ / "kernel-metadata.json").write_text(json.dumps({"dataset_sources": ["c/z"]}))
    out = tmp_path / "new"
    N.main([str(od), str(pd_), "1", "casmi-own-x", str(out), "--user", "u"])
    got = json.loads((out / "casmi-own-x.ipynb").read_text())
    assert [N.text(c) for c in got["cells"]] == ["swap", "NEON", "post"]
    md = json.loads((out / "kernel-metadata.json").read_text())
    assert md["id"] == "u/casmi-own-x" and md["dataset_sources"] == ["c/z"]
    with pytest.raises(SystemExit):
        N.main([str(od), str(pd_), "1", "casmi-own-x", str(out), "--user", "u"])  # refuses to overwrite


def test_append_puts_the_cell_last_without_an_anchor():
    ours = nb([cell("a"), cell("b")])
    pub = nb([cell("x"), cell("NEON")])
    out = N.insert(ours, pub, pub_index=1, append=True)
    assert [N.text(c) for c in out["cells"]] == ["a", "b", "NEON"]
    with pytest.raises(ValueError):
        N.insert(nb([cell("NEON")]), pub, pub_index=1, append=True)


def test_main_append(tmp_path):
    od, pd_ = tmp_path / "ours", tmp_path / "pub"
    od.mkdir(), pd_.mkdir()
    (od / "o.ipynb").write_text(json.dumps(nb([cell("a"), cell("b")])))
    (od / "kernel-metadata.json").write_text(json.dumps({"id": "u/o", "title": "o", "code_file": "o.ipynb", "dataset_sources": []}))
    (pd_ / "p.ipynb").write_text(json.dumps(nb([cell("x"), cell("NEON")])))
    (pd_ / "kernel-metadata.json").write_text(json.dumps({"dataset_sources": ["c/z"]}))
    N.main([str(od), str(pd_), "1", "s", str(tmp_path / "new"), "--append"])
    got = json.loads((tmp_path / "new" / "s.ipynb").read_text())
    assert [N.text(c) for c in got["cells"]] == ["a", "b", "NEON"]
