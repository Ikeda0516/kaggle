"""12-08 H-EV250: exp/2026-12-08/evscore.py scores lists on the class-1 set and sets the order beside Public."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-08")]

import evscore as S  # noqa: E402

ANS = {"m1": "A", "m2": "B", "m3": "C", "m4": "D"}


def test_rr_uses_the_first_match_within_25():
    lists = {"m1": ["A", "X"], "m2": ["X", "B"], "m3": ["X"] * 25 + ["C"], "m4": []}
    assert list(S.rr(lists, ANS, sorted(ANS))) == [1.0, 0.5, 0.0, 0.0]


def test_pair_counts_moves_and_signs():
    mols = sorted(ANS)
    a = {"m1": ["A"], "m2": ["B"], "m3": ["X", "C"], "m4": ["D"]}
    b = {"m1": ["X", "A"], "m2": ["B"], "m3": ["C"], "m4": ["D"]}
    p = S.pair(S.rr(a, ANS, mols), S.rr(b, ANS, mols), a, b, mols)
    assert p["diff"] == pytest.approx(0.0)
    assert (p["up"], p["down"], p["moves"]) == (1, 1, 2)
    assert p["se"] == pytest.approx(np.std([0.5, 0, -0.5, 0], ddof=1) / 2)


def test_spearman_handles_ties_and_constant_input():
    assert S.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert S.spearman([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
    assert np.isnan(S.spearman([1, 1, 1], [1, 2, 3]))
    assert S.spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(np.corrcoef([0.5, 0.5, 2], [0, 1, 2])[0, 1])


def test_table_pairs_against_the_reference_and_reads_public_only_for_scored_tags():
    lists = {"ref": {m: [a] for m, a in ANS.items()}, "b": {m: ["X", a] for m, a in ANS.items()}}
    t = S.table(lists, ANS, "ref", {"ref": 0.523, "b": 0.531, "gone": 0.5})
    assert t["mrr"] == {"ref": 1.0, "b": 0.5}
    assert t["pairs"]["b"]["diff"] == pytest.approx(-0.5) and "ref" not in t["pairs"]
    assert t["public"]["tags"] == ["b", "ref"] and t["public"]["spearman"] == pytest.approx(-1.0)


def test_parse_reads_optional_public():
    assert S.parse(["n523snap=0.523", "n523mf"]) == [("n523snap", 0.523), ("n523mf", None)]
