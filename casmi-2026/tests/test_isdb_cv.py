"""12-09 H-ISDB: exp/2026-12-09/isdb_cv.py re-ranks the chain's 25 with ISDB in-silico spectra as registered in PLAN.md."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09"), str(ROOT / "exp/2026-12-08")]

import isdb_cv as I  # noqa: E402


def test_half_is_deterministic_and_balanced():
    keys = ["K%05d" % i for i in range(2000)]
    h = [I.half(k) for k in keys]
    assert h == [I.half(k) for k in keys]
    assert set(h) == {0, 1} and 0.45 < np.mean(h) < 0.55


def test_rerank_needs_two_candidates_with_spectra():
    keys = ["a", "b", "c"]
    assert I.rerank(keys, {"c": 0.9}, 8.0) == keys
    assert I.rerank(keys, {}, 8.0) == keys
    assert I.rerank(keys, {"b": 0.1, "c": 0.9}, 0.0) == keys


def test_rerank_moves_a_strong_match_up_by_the_weight():
    keys = ["a", "b", "c", "d"]
    cos = {"a": 0.1, "c": 0.9, "d": 0.1}
    # median 0.1: c gains w * 0.8; base scores -log(1..4)
    assert I.rerank(keys, cos, 0.5) == ["a", "b", "c", "d"]  # 0.4 < log(3) - log(2) = 0.405
    assert I.rerank(keys, cos, 0.6) == ["a", "c", "b", "d"]  # 0.48 > 0.405, < log(3) = 1.10
    assert I.rerank(keys, cos, 2.0) == ["c", "a", "b", "d"]  # 1.6 > log(3)


def test_rerank_median_neutral_keeps_missing_candidates_in_place():
    keys = ["a", "b", "c"]
    cos = {"a": 0.5, "c": 0.5}
    # all present candidates equal the median: nothing moves, b (missing) keeps rank 2
    assert I.rerank(keys, cos, 8.0) == keys


def test_rerank_zero_variant_penalises_missing_candidates():
    keys = ["a", "b", "c"]
    cos = {"a": 0.5, "c": 0.5}
    # missing b counts as cosine 0: b drops by w * 0.5 = 4 below c
    assert I.rerank(keys, cos, 8.0, neutral="zero") == ["a", "c", "b"]


def test_rerank_keeps_order_on_ties_and_length():
    keys = ["k%d" % i for i in range(25)]
    cos = {k: 0.3 for k in keys}
    assert I.rerank(keys, cos, 4.0) == keys


def test_best_cos_same_polarity_and_two_pairs():
    q = [dict(mz=np.array([100.0, 150.0, 200.0]), it=np.array([1.0, 1.0, 1.0]), mode=1),
         dict(mz=np.array([100.0, 150.0]), it=np.array([1.0, 1.0]), mode=-1)]
    specs = {1: [(np.array([100.0, 150.0, 200.0]), np.array([1.0, 1.0, 1.0]))],
             -1: [(np.array([100.0]), np.array([1.0]))]}
    c = I.best_cos(q, specs)
    assert abs(c - 1.0) < 1e-9
    # only one matched pair in the negative mode: not counted
    assert I.best_cos(q[1:], specs) == 0.0
    # no spectrum of the query's polarity
    assert I.best_cos(q[1:], {1: specs[1]}) == 0.0


def test_boot_se_matches_the_plain_formula_roughly():
    rng = np.random.default_rng(0)
    x = rng.normal(0.01, 0.1, 800)
    se = I.boot_se(x, n=2000, seed=1)
    assert abs(se - x.std(ddof=1) / np.sqrt(len(x))) < 0.0008
