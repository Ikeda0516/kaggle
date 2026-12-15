"""Tests for exp/2026-12-11/netprop.py (H-NET, PLAN.md 12-11 14:18): rerank candidates through the test's own spectral network."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
import netprop as N  # noqa: E402


def spec(mzs, ints, pmz, mode="pos"):
    return (mode, N.prep(mzs, ints, pmz))


def test_prep_drops_precursor_region_and_zero_peaks_and_normalises():
    mz, w, p = N.prep([50.0, 100.0, 199.8, 200.0, 250.0], [1.0, 4.0, 0.0, 9.0, 1.0], 200.0)
    assert p == 200.0
    assert list(mz) == [50.0, 100.0]  # 199.8 has no intensity; 200.0 and 250.0 are within 0.5 of or above the precursor
    assert np.linalg.norm(w) == pytest.approx(1.0)
    assert w[1] == pytest.approx(2 * w[0])  # square root of the intensity
    mz, w, _ = N.prep([], [], 100.0)
    assert len(mz) == 0 and len(w) == 0


def test_prep_keeps_the_strongest_peaks():
    mz, _, _ = N.prep(np.arange(1, 101, dtype=float), np.arange(1, 101, dtype=float), 500.0, k=3)
    assert sorted(mz) == [98.0, 99.0, 100.0]


def test_modcos_identical_shifted_and_unrelated():
    a = N.prep([50.0, 80.0, 120.0], [1.0, 1.0, 1.0], 200.0)
    assert N.modcos(a, a) == pytest.approx(1.0)
    b = N.prep([50.0, 80.0 + 14.016, 120.0 + 14.016], [1.0, 1.0, 1.0], 214.016)  # a methylated analogue
    assert N.modcos(a, b) == pytest.approx(1.0)
    c = N.prep([60.0, 90.0, 130.0], [1.0, 1.0, 1.0], 200.0)
    assert N.modcos(a, c) == 0.0
    assert N.modcos(a, N.prep([], [], 200.0)) == 0.0


def test_modcos_uses_each_peak_once():
    a = N.prep([100.0], [1.0], 300.0)
    b = N.prep([100.0, 100.01], [1.0, 1.0], 300.0)  # both peaks of b are within the tolerance of the one peak of a
    assert N.modcos(a, b) == pytest.approx(1 / np.sqrt(2))


def test_mol_sim_compares_the_same_ion_mode_only():
    p = spec([50.0, 80.0], [1.0, 1.0], 200.0, "pos")
    n = spec([50.0, 80.0], [1.0, 1.0], 200.0, "neg")
    assert N.mol_sim([p], [n]) == 0.0
    assert N.mol_sim([p, n], [n]) == pytest.approx(1.0)
    assert N.mol_sim([], [p]) == 0.0


def test_sim_matrix_is_symmetric_with_zero_diagonal():
    p = spec([50.0, 80.0], [1.0, 1.0], 200.0)
    q = spec([50.0, 90.0], [1.0, 1.0], 200.0)
    s = N.sim_matrix([[p], [p], [q]])
    assert s.shape == (3, 3)
    assert np.allclose(s, s.T)
    assert np.all(np.diag(s) == 0)
    assert s[0, 1] == pytest.approx(1.0)
    assert 0 < s[0, 2] < 1


def test_neighbors_threshold_and_self():
    s = np.array([[0, 0.9, 0.5], [0.9, 0, 0.65], [0.5, 0.65, 0]])
    nb = N.neighbors(s, 0.6)
    assert nb[0] == [(1, 0.9)]
    assert nb[1] == [(0, 0.9), (2, 0.65)]
    assert nb[2] == [(1, 0.65)]
    assert N.neighbors(s, 0.95) == [[], [], []]


def test_tanimoto_on_bit_sets():
    assert N.tanimoto(frozenset({1, 2}), frozenset({1, 2})) == 1.0
    assert N.tanimoto(frozenset({1, 2}), frozenset({2, 3})) == pytest.approx(1 / 3)
    assert N.tanimoto(None, frozenset({1})) == 0.0
    assert N.tanimoto(frozenset(), frozenset()) == 0.0


def test_consensus_weights_neighbours_and_their_ranks():
    a, b, c = frozenset({1, 2, 3}), frozenset({7, 8, 9}), frozenset({1, 2, 3, 4})
    # one neighbour (weight 1) whose first guess is a and second guess b
    cons = N.consensus([a, b, None], [(1.0, [a, b])], nref=1)
    assert list(cons) == [1.0, 0.0, 0.0]
    cons = N.consensus([a, b], [(1.0, [a, b])], nref=2)
    assert cons[0] == pytest.approx(1.0) and cons[1] == pytest.approx(0.5)  # b is the neighbour's second guess: 1/2
    # two neighbours, weighted mean
    cons = N.consensus([a, c], [(0.8, [a]), (0.2, [c])], nref=1)
    assert cons[0] == pytest.approx(0.8 * 1.0 + 0.2 * 0.75)
    assert cons[1] == pytest.approx(0.8 * 0.75 + 0.2 * 1.0)
    assert list(N.consensus([a], [], nref=1)) == [0.0]


def test_rerank_lambda_zero_and_no_neighbours_keep_the_order():
    assert N.rerank(5, np.array([0, 0, 1.0, 0, 0]), lam=0.0, k=5, keep1=False) == [0, 1, 2, 3, 4]
    assert N.rerank(5, np.zeros(5), lam=4.0, k=5, keep1=False) == [0, 1, 2, 3, 4]


def test_rerank_moves_a_supported_candidate_up_within_k_only():
    cons = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    # 1/3 + 1 beats 1/1: the third becomes first; the sixth is outside K = 3 and stays where it is
    assert N.rerank(6, cons, lam=1.0, k=3, keep1=False) == [2, 0, 1, 3, 4, 5]
    # keep1: the first stays first, the supported third passes the second
    assert N.rerank(6, cons, lam=1.0, k=3, keep1=True) == [0, 2, 1, 3, 4, 5]
    # a small lambda is not enough: 1/3 + 0.1 < 1/2
    assert N.rerank(6, cons, lam=0.1, k=3, keep1=False) == [0, 1, 2, 3, 4, 5]
    # ties keep the old order
    assert N.rerank(3, np.array([0.0, 0.5, 0.0]), lam=1.0, k=3, keep1=False) == [0, 1, 2]  # 1 vs 1/2 + 1/2


def test_rerank_short_lists():
    assert N.rerank(0, np.zeros(0), lam=1.0, k=5, keep1=False) == []
    assert N.rerank(2, np.array([0.0, 1.0]), lam=1.0, k=5, keep1=False) == [1, 0]
    assert N.rerank(1, np.array([1.0]), lam=1.0, k=5, keep1=True) == [0]


def test_grid_and_choose_prefer_the_cautious_rule_on_ties():
    g = N.grid()
    assert len(g) == 3 * 5 * 3 * 2 * 2
    assert len(set(g)) == len(g)
    tune = {r: 0.001 for r in g}
    pick = N.choose(tune)
    assert pick == (0.8, 0.25, 3, 1, True)  # (tau, lam, k, nref, keep1): keep1, the smallest lambda and K, the largest tau
    best = (0.6, 4.0, 10, 3, False)
    tune[best] = 0.002
    assert N.choose(tune) == best


def test_verdict():
    assert N.verdict(dict(diff=0.004, se=0.002), dict(diff=-0.001, se=0.002))
    assert not N.verdict(dict(diff=0.001, se=0.002), dict(diff=0.0, se=0.002))  # hold d < SE
    assert not N.verdict(dict(diff=0.004, se=0.002), dict(diff=-0.003, se=0.002))  # ev250 d < -SE


def test_apply_order():
    assert N.apply_order(["a", "b", "c"], [2, 0, 1]) == ["c", "a", "b"]


# ---------------------------------------------------------------- H-NET2 (PLAN.md 12-11 14:23)
def test_modcos_counts_the_matched_peaks():
    a = N.prep([50.0, 80.0, 120.0], [1.0, 1.0, 1.0], 200.0)
    b = N.prep([50.0, 80.0, 130.0], [1.0, 1.0, 1.0], 200.0)
    s, n = N.modcos(a, b, with_n=True)
    assert n == 2 and s == pytest.approx(2 / 3)
    assert N.modcos(a, N.prep([], [], 200.0), with_n=True) == (0.0, 0)


def test_mol_sim_and_sim_matrix_need_enough_matched_peaks():
    few = spec([50.0, 80.0], [1.0, 1.0], 200.0)
    many = spec([float(x) for x in range(50, 120, 10)], [1.0] * 7, 200.0)
    assert N.mol_sim([few], [few]) == pytest.approx(1.0)
    assert N.mol_sim([few], [few], min_peaks=6) == 0.0  # two matched peaks are not an edge
    assert N.mol_sim([many], [many], min_peaks=6) == pytest.approx(1.0)
    s = N.sim_matrix([[few], [few], [many], [many]], min_peaks=6)
    assert s[0, 1] == 0.0 and s[2, 3] == pytest.approx(1.0)


def test_new_lists_shield_keeps_the_first_guess():
    a, b = frozenset({1, 2, 3}), frozenset({7, 8, 9})
    sim = np.array([[0.0, 0.9], [0.9, 0.0]])
    sets = {"x": dict(mols=["m0", "m1"], okeys=[["k_b", "k_a"], ["k_a", "k_b"]], fps=[[b, a], [a, b]], sim=sim)}
    rule = (0.6, 4.0, 5, 1, False)
    free = N.new_lists(sets, rule)
    assert free[("x", "m0")] == ["k_a", "k_b"]  # m0's second guess looks like m1's first guess
    held = N.new_lists(sets, rule, shield={("x", "m0"): True})
    assert held[("x", "m0")] == ["k_b", "k_a"]
    assert held[("x", "m1")] == free[("x", "m1")]


def test_shields_read_the_first_guess_evidence(tmp_path):
    import pandas as pd

    t = pd.DataFrame(dict(set=["np3", "np3", "np3", "ev250x"], mol=["a", "a", "b", "a"], pos=[0, 1, 0, 0],
                          okey=["K1", "K2", "K3", "K1"], best=[0.85, 0.99, float("nan"), 0.5]))
    p = tmp_path / "t.parquet"
    t.to_parquet(p)
    sh = N.shields(p)
    assert sh["np3"] == {"a": (True, "K1"), "b": (False, "K3")}  # NaN (no library spectrum) is not a shield
    assert sh["ev250x"] == {"a": (False, "K1")}


def test_new_lists_whole_shield_keeps_the_whole_list():
    a, b, c = frozenset({1, 2, 3}), frozenset({7, 8, 9}), frozenset({4, 5, 6})
    sim = np.array([[0.0, 0.9], [0.9, 0.0]])
    sets = {"x": dict(mols=["m0", "m1"], okeys=[["k_b", "k_c", "k_a"], ["k_a", "k_b", "k_c"]], fps=[[b, c, a], [a, b, c]],
                      sim=sim)}
    rule = (0.6, 4.0, 5, 1, False)
    first_only = N.new_lists(sets, rule, shield={("x", "m0"): True})
    assert first_only[("x", "m0")] == ["k_b", "k_a", "k_c"]  # the first stays, the rest follows the network
    whole = N.new_lists(sets, rule, shield={("x", "m0"): True}, whole=True)
    assert whole[("x", "m0")] == ["k_b", "k_c", "k_a"]
    assert whole[("x", "m1")] == first_only[("x", "m1")]
