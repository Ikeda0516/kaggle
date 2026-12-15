"""Tests for exp/2026-12-11/neondump.py (H-TUNE, PLAN.md 12-11): add a side-effect-only dump of neon17's fusion inputs to a notebook."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
import neondump as D  # noqa: E402

# a tiny stand-in with the same anchor lines as the neon17 cell
CELL = '''NEON17_ON = True
NEON17_END_HOURS = 8.75

def run(work_dir, rows, alpha_jn=0.45, w_log=0.31, rrf_alpha=0.25):
    sub_orig = {"x": 1}
    col = "smiles"
    n_jn4_full4 = 0

    for row in sub_df.itertuples(index=False):
        pass
    new_preds = []
    for mid, top25, valid, sig_self, jn, mat in rows:
        cols_self = [mat[:, 0]]
        jn_cols = [jn] if jn is not None else []
        jn_wsum = 1.0 if jn is not None else 0.0
        if jn_wsum > 0.0 and alpha_jn > 0.0:
            jn4_z = n5._zscore(jn, valid)
            lin = (1.0 - alpha_jn) * sig_self + alpha_jn * jn4_z
        else:
            lin = sig_self
        z_lin = n5._zscore(lin, valid)
        new_preds.append(mid)
    new_df = sub_orig.copy()
    new_df[col] = new_preds
    return new_df
'''


def nb_with(cell_src):
    return {"cells": [{"cell_type": "code", "source": "x = 1", "outputs": [], "execution_count": None, "metadata": {}},
                      {"cell_type": "code", "source": cell_src, "outputs": [], "execution_count": None, "metadata": {}}],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def test_patch_adds_three_blocks_and_keeps_the_rest():
    out = D.patch_source(CELL)
    assert out.count("_NEON17_DUMP") >= 3
    stripped = out
    for blk in D.BLOCKS:
        stripped = stripped.replace(blk, "")
    assert stripped == CELL  # only insertions


def test_patch_refuses_missing_or_double_anchor():
    with pytest.raises(ValueError):
        D.patch_source(CELL.replace("        z_lin = n5._zscore(lin, valid)\n", ""))
    with pytest.raises(ValueError):
        D.patch_source(CELL + "\n        z_lin = n5._zscore(lin, valid)\n")
    with pytest.raises(ValueError):
        D.patch_source(D.patch_source(CELL))  # already patched


def test_patched_code_runs_and_dumps(tmp_path):
    class N5:
        @staticmethod
        def _zscore(v, valid=None):
            v = np.asarray(v, float)
            return (v - v.mean()) / (v.std() or 1.0)

    class N7:
        @staticmethod
        def _rrf_of_cols(mat, valid, k_rrf=4.0):
            return np.asarray(mat, float).sum(axis=1)

    class Sub(dict):
        def itertuples(self, index=False):
            return iter(())

    ns = {"n5": N5, "n7": N7, "np": np, "sub_df": Sub()}
    exec(compile(D.patch_source(CELL), "cell", "exec"), ns)  # noqa: S102 - our own test stand-in
    rows = [("m1", ["a", "b", "c"], np.array([True, True, True]), np.array([1.0, 0.0, -1.0]), np.array([0.5, 0.5, 0.0]),
             np.array([[1.0, 2.0], [0.0, 1.0], [3.0, 0.0]])),
            ("m2", ["d", "e", "f"], np.array([True, False, True]), np.array([0.0, 1.0, 2.0]), None,
             np.array([[1.0], [2.0], [3.0]]))]
    ns["run"](tmp_path, rows)
    got = json.loads((tmp_path / "neon17_dump.json").read_text())
    assert got["alpha_jn"] == 0.45 and got["w_log"] == 0.31 and got["rrf_alpha"] == 0.25
    r1, r2 = got["rows"]
    assert r1["mid"] == "m1" and r1["top25"] == ["a", "b", "c"] and r1["jn4_z"] is not None and len(r1["z_rrf"]) == 3
    assert r2["jn4_z"] is None and r2["valid"] == [True, False, True]
    assert r1["sig_self"] == [1.0, 0.0, -1.0]
    assert r1["z_rrf_self"] == [1.0, 0.0, 3.0] and r1["z_rrf"] == [3.0, 1.0, 3.0]  # the stand-in RRF sums the columns


def test_dump_failure_never_breaks_the_cell(tmp_path):
    ns = {"n5": None, "n7": None, "np": np, "sub_df": None}
    src = D.patch_source(CELL)
    # n5 None makes the original code fail first; check the dump blocks alone are wrapped
    for blk in D.BLOCKS:
        assert "try:" in blk and "except Exception" in blk


def test_patch_notebook_cell_by_marker(tmp_path):
    nb = nb_with(CELL)
    out = D.patch_notebook(nb)
    assert "_NEON17_DUMP" in "".join(out["cells"][1]["source"]) and out["cells"][0]["source"] == "x = 1"
    with pytest.raises(ValueError):
        D.patch_notebook(nb_with("print(1)"))
