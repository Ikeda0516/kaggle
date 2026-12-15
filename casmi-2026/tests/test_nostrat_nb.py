"""H-NOSTRAT (PLAN.md 12-08): exp/2026-12-08/nostrat_nb.py."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "nostrat_nb", ROOT / "exp/2026-12-08/nostrat_nb.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

META = {
    "id": "someone/base-nb", "id_no": 1, "title": "Base NB",
    "code_file": "base-nb.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": False, "enable_gpu": True,
    "enable_tpu": False, "enable_internet": False, "keywords": ["gpu"],
    "dataset_sources": ["a/b", "c/d"], "kernel_sources": ["e/f"],
    "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
    "model_sources": [], "docker_image": "img@sha256:00",
    "machine_shape": "NvidiaTeslaT4",
}


def nb_of(sources):
    cells = []
    for kind, src in sources:
        cells.append(dict(cell_type=kind, metadata={}, source=src,
                          **({"outputs": [], "execution_count": None}
                             if kind == "code" else {})))
    return dict(nbformat=4, nbformat_minor=5, metadata={}, cells=cells)


def base_dir(tmp_path, sources):
    d = tmp_path / "base"
    d.mkdir()
    (d / "base-nb.ipynb").write_text(json.dumps(nb_of(sources)))
    (d / "kernel-metadata.json").write_text(json.dumps(META))
    return d


def test_one_line_changes(tmp_path):
    src = [("markdown", "# title"),
           ("code", "x = 1\n"),
           ("code", ["# STRAT cell\n", "STRAT_ON = True\n",
                     "STRAT_GROUP = 'weak'\n"]),
           ("code", "print('STRAT_ON = True is only text here')\n")]
    out = tmp_path / "out"
    S.build(base_dir(tmp_path, src), out, "casmi-own-k527-nostrat",
            "casmi own k527 nostrat", "me")
    nb = json.loads((out / "casmi-own-k527-nostrat.ipynb").read_text())
    texts = ["".join(c["source"]) if isinstance(c["source"], list)
             else c["source"] for c in nb["cells"]]
    assert texts[0] == "# title" and texts[1] == "x = 1\n"
    assert texts[2].splitlines()[1].startswith("STRAT_ON = False")
    assert texts[2].splitlines()[0] == "# STRAT cell"
    assert texts[2].splitlines()[2] == "STRAT_GROUP = 'weak'"
    assert texts[3] == "print('STRAT_ON = True is only text here')\n"
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "me/casmi-own-k527-nostrat"
    assert meta["title"] == "casmi own k527 nostrat"
    assert meta["code_file"] == "casmi-own-k527-nostrat.ipynb"
    assert meta["is_private"] is True and meta["enable_internet"] is False
    assert "id_no" not in meta
    for k in ("dataset_sources", "kernel_sources", "competition_sources",
              "model_sources", "enable_gpu", "docker_image",
              "machine_shape"):
        assert meta[k] == META[k]


def test_refuses_when_not_exactly_one(tmp_path):
    for src in ([("code", "y = 2\n")],
                [("code", "STRAT_ON = True\n"),
                 ("code", "STRAT_ON = True\n")]):
        d = tmp_path / f"t{len(src)}"
        d.mkdir()
        with pytest.raises(SystemExit):
            S.build(base_dir(d, src), d / "out", "s", "t", "me")
