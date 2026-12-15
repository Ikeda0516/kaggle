"""12-09 H-ISOBOUND: exp/2026-12-09/isobound.py (why added scorers do not fix the isomer mistakes)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09")]

import isobound as B  # noqa: E402


def test_binned_and_bcos():
    a = B.binned([100.05, 100.15, 200.0, 0.0], [0.6, 0.8, 1.0, 5.0])  # the first two share a 0.2 Da bin; padding dropped
    assert a[0].tolist() == [500, 1000] and a[1].tolist() == pytest.approx([1.4, 1.0])
    assert B.bcos(a, a) == pytest.approx(1.0)
    b = B.binned([200.1], [1.0])
    assert B.bcos(a, b) == pytest.approx(1.0 / np.sqrt(1.4**2 + 1.0))
    assert B.bcos(a, B.binned([], [])) == 0.0


def test_ce_match_and_win_share():
    assert B.ce_match(float("nan"), float("nan")) and B.ce_match(20.0, 25.0) and not B.ce_match(20.0, 25.5)
    assert not B.ce_match(20.0, float("nan"))
    assert B.win_share([1, 2, 3], [0, 2, 4]) == pytest.approx(0.5)
    assert np.isnan(B.win_share([], []))


def test_list_pairs_same_formula_and_hard_flag():
    keys = ["W1", "A", "X", "W2", None]
    smiles = ["w1", "a", "x", "w2", "bad"]
    cos = {"w1": 0.5, "a": 0.4, "x": 0.9, "w2": 0.1}
    forms = {"w1": "C6", "a": "C6", "x": "C7", "w2": "C6", "bad": None}
    p = B.list_pairs(keys, smiles, cos, forms, "A")
    assert [(r[0], r[1]) for r in p] == [(2, 1), (2, 4)]  # X has another formula, None keys are skipped
    assert p[0][2:4] == (0.4, 0.5)
    assert B.list_pairs(keys, smiles, cos, forms, "Z") == []
    assert B.list_pairs(keys, smiles, {"w1": 0.5}, forms, "A") == []  # the answer without a cosine


def test_triplets_pick_replicates_and_isomers_under_matched_conditions():
    # spectra: struct, group, ce
    struct = np.array([0, 0, 0, 1, 1, 2, 3])
    group = np.array([5, 5, 5, 5, 5, 5, 6])
    ce = np.array([20.0, 22.0, 60.0, 21.0, 70.0, 20.0, 20.0])
    fid = np.array([0, 0, 1, 0])  # 0 and 1 and 3 share a formula; 3 is in another group
    val = np.array([True, False, True, False])
    rows = B.triplets(struct, group, ce, fid, val, np.random.default_rng(0), 100)
    assert rows
    for q, r1, r2, s2 in rows:
        assert struct[q] == 0 and struct[r1] == 0 and q != r1  # only structure 0 is val with a replicate and an isomer
        assert s2 == 1 and struct[r2] == 1 and group[r2] == group[q]
        assert B.ce_match(ce[q], ce[r1]) and B.ce_match(ce[q], ce[r2])
    assert {(int(q), int(r1)) for q, r1, _, _ in rows} <= {(0, 1), (1, 0)}


def test_tani_bin():
    assert B.tani_bin(0.0) == "0.0-0.3" and B.tani_bin(0.42) == "0.3-0.5" and B.tani_bin(1.0) == "0.7-1.0"
    assert B.tani_bin(float("nan")) == "nan"
