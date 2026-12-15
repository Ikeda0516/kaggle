"""Tests for exp/2026-12-11/neglib.py (H-NEGLIB, PLAN.md 12-11): negative library evidence."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
import neglib as G  # noqa: E402


def test_vec_and_cos():
    a = G.vec([100.0, 150.0, 200.0], [1.0, 0.25, 0.0])
    assert set(a) == {G.binof(100.0), G.binof(150.0)}  # zero intensity dropped
    assert G.cos(a, a) == pytest.approx(1.0)
    b = G.vec([100.001, 300.0], [1.0, 1.0])
    c = G.cos(a, b)
    assert 0 < c < 1
    assert G.cos(a, G.vec([500.0], [1.0])) == 0.0
    assert G.cos({}, a) == 0.0
    assert G.vec(np.array([100.0, 0.0]), np.array([1.0, 0.0])) == {G.binof(100.0): 1.0}  # zero padding dropped


def test_vec_neighbour_bins_match():
    assert G.binof(100.0049) != G.binof(100.0051)  # 0.0002 apart, on both sides of a bin edge
    assert G.cos(G.vec([100.0049], [1.0]), G.vec([100.0051], [1.0])) == pytest.approx(1.0)


def test_add_core():
    assert G.add_core("[M+H-H2O]+") == G.add_core("[M-H2O+H]+") == G.add_core("M-H2O+H")
    assert G.add_core("[M+H]+") == G.add_core("[M+H]1+") == G.add_core("M+H")
    assert G.add_core("[M+H]+") != G.add_core("[M+Na]+")
    assert G.add_core("[2M+H]+") != G.add_core("[M+H]+")
    assert G.add_core("[M]+") == "M|"


def test_demote_moves_flagged_positions_to_the_end_keeping_order():
    keys = ["a", "b", "c", "d"]
    assert G.demote(keys, [True, False, True, False]) == ["b", "d", "a", "c"]
    assert G.demote(keys, [False] * 4) == keys
    assert G.demote(["a", "a", "b"], [False, True, False]) == ["a", "b", "a"]  # by position, not by key


def test_rr_of():
    assert G.rr_of(["x", "a", "b"], "a") == pytest.approx(0.5)
    assert G.rr_of(["x"], "a") == 0.0
    assert G.rr_of(["a"] + ["z"] * 30, "a") == 1.0
    assert G.rr_of(["z"] * 25 + ["a"], "a") == 0.0  # beyond 25
    assert G.rr_of([None, "a"], "a") == pytest.approx(0.5)


def test_refuted_rule():
    row = dict(n_ref=3, best=0.2, n_add=1, best_add=0.25, n_nc=2, best_nc=0.1)
    assert G.refuted(row, 0.5, "mode") and G.refuted(row, 0.5, "adduct") and G.refuted(row, 0.5, "nocopy")
    assert not G.refuted(row, 0.1, "mode")
    assert not G.refuted(dict(n_ref=0, best=np.nan, n_add=0, best_add=np.nan, n_nc=0, best_nc=np.nan), 0.9, "mode")
    assert not G.refuted(dict(n_ref=2, best=0.1, n_add=0, best_add=np.nan, n_nc=2, best_nc=0.1), 0.5, "adduct")


def test_flags_keep_first():
    rows = [dict(n_ref=1, best=0.0, n_add=1, best_add=0.0, n_nc=1, best_nc=0.0)] * 3
    assert G.flags(rows, 0.5, "mode", keep1=False) == [True, True, True]
    assert G.flags(rows, 0.5, "mode", keep1=True) == [False, True, True]
    assert G.flags([], 0.5, "mode", keep1=True) == []


def test_rules_are_ordered_from_cautious():
    r = G.rules()
    assert r[0][2] is True and r[0][1] == "adduct" and r[0][0] == min(G.TAUS)  # keep rank 1, same adduct, lowest tau
    assert len(r) == len(set(r)) == 2 * 2 * len(G.TAUS)


def test_rules_keep1_only():
    r = G.rules(keep1s=(True,))
    assert len(r) == 2 * len(G.TAUS) and all(x[2] is True for x in r)
    assert r == [x for x in G.rules() if x[2]]


def test_choose_prefers_the_cautious_rule_on_ties():
    r = G.rules()
    tune = {x: 0.0 for x in r}
    assert G.choose(tune) == r[0]
    tune[r[5]] = 0.01
    tune[r[7]] = 0.01
    assert G.choose(tune) == r[5]


def test_verdict():
    assert G.verdict(dict(diff=0.004, se=0.002), [dict(diff=-0.001, se=0.002), dict(diff=0.0, se=0.001)])
    assert not G.verdict(dict(diff=0.001, se=0.002), [dict(diff=0.0, se=0.001)])
    assert not G.verdict(dict(diff=0.004, se=0.002), [dict(diff=-0.003, se=0.002)])
