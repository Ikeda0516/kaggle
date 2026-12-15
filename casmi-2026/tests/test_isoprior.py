"""exp/2026-12-07/isoprior.py: the prior lookup and the prior formulas (H-ISOPRIOR)."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "exp/2026-12-07"))
spec = importlib.util.spec_from_file_location("isoprior", ROOT / "exp/2026-12-07/isoprior.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_priors_formulas_and_missing():
    assert P.priors(None) == (None, None, None)
    p1, p2, p3 = P.priors([2, 9, 1.5, 0.5])
    assert math.isclose(p1, 1 + 0.5 * math.log(10)) and math.isclose(p2, 2.0) and math.isclose(p3, p1 + p2)
    assert P.priors([0, 0, 0.0, 0.0]) == (0.0, 0.0, 0.0)


def test_lookup_merges_tables_and_duplicates(tmp_path):
    def put(pre, ik, npb, refs, lsid, lpmid):
        np.save(tmp_path / f"{pre}_ik14.npy", np.array(ik, dtype="S14"))
        np.save(tmp_path / f"{pre}_np.npy", np.array(npb, dtype="u1"))
        np.save(tmp_path / f"{pre}_lotus_refs.npy", np.array(refs, dtype="u2"))
        np.save(tmp_path / f"{pre}_lsid.npy", np.array(lsid, dtype="f2"))
        np.save(tmp_path / f"{pre}_lpmid.npy", np.array(lpmid, dtype="f2"))

    put("pc", ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "AAAAAAAAAAAAAA"], [1, 0, 2], [3, 0, 1], [1.0, 2.0, 0.5], [0.0, 1.0, 2.0])
    put("delta_pc", ["CCCCCCCCCCCCCC"], [4], [0], [0.25], [0.0])
    put("growth_pc", ["ZZZZZZZZZZZZZZ"], [0], [0], [0.0], [0.0])
    got = P.lookup(["AAAAAAAAAAAAAA", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD", None], root=tmp_path, step=2)
    assert got["AAAAAAAAAAAAAA"] == [3, 3, 1.0, 2.0]
    assert got["CCCCCCCCCCCCCC"] == [4, 0, 0.25, 0.0]
    assert "DDDDDDDDDDDDDD" not in got and "BBBBBBBBBBBBBB" not in got


def test_reorder_with_missing_prior_keeps_slot():
    import fiso
    e = [["a", "F", 0.1], ["b", "F", None], ["c", "F", 5.0]]
    assert fiso.reorder(e, 100.0, False, 2) == [2, 1, 0]
