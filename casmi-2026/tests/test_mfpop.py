"""12-08 H-MULTIFAM diagnostics: tests of exp/2026-12-08/mfpop.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mfpop", ROOT / "exp/2026-12-08/mfpop.py")
MP = importlib.util.module_from_spec(spec)
sys.modules["mfpop"] = MP
spec.loader.exec_module(MP)


def test_rr():
    assert MP.rr(["a", "b"], "b") == 0.5
    assert MP.rr(["a"], "z") == 0.0
    assert MP.rr([], "a") == 0.0


def test_bins_put_missing_first_and_split_by_quantiles():
    pops = [None, 1.0, 2.0, 3.0, 4.0]
    gains = [0.5, 0.0, 0.1, -0.1, 0.2]
    out = MP.bins(gains, pops, 2)
    assert out[0]["label"] == "no prior" and out[0]["n"] == 1 and np.isclose(out[0]["mean"], 0.5)
    assert [b["n"] for b in out[1:]] == [2, 2]
    assert np.isclose(out[1]["mean"], 0.05) and np.isclose(out[2]["mean"], 0.05)


def test_changed_pairs():
    hold = [["s", "m", "N2", "x"], ["s", "n", "N2", "y"]]
    new = {"s|m": ["b", "a"], "s|n": ["y"]}
    old = {"s|m": ["a", "b"], "s|n": ["y"]}
    assert MP.changed_pairs(hold, new, old) == [("s|m", "b", "a", "x")]
