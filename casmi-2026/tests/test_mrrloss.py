"""12-09 H-BOTTLENECK: exp/2026-12-09/mrrloss.py decomposes the chain's MRR loss."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09")]

import mrrloss as B  # noqa: E402


def test_first_rank_and_rr_count_wasted_slots():
    keys = ["a", None, "a", "b"]
    assert B.first_rank(keys, "b") == 4 and B.rr(keys, "b") == pytest.approx(0.25)
    assert B.first_rank(keys, "z") is None and B.rr(keys, "z") == 0.0
    assert B.rr(["x"] * 25 + ["b"], "b") == 0.0  # only the first 25 count


def test_tidy_drops_repeats_and_unreadable_and_never_lowers_the_answer():
    assert B.tidy(["a", None, "a", "b", "c", "b"]) == ["a", "b", "c"]
    keys = ["a", None, "a", "b"]
    assert B.rr(B.tidy(keys), "b") == pytest.approx(0.5)
    assert B.rr(B.tidy(keys), "b") >= B.rr(keys, "b")


def test_fill_keeps_the_final_ranks_and_adds_new_candidates_in_order():
    assert B.fill(["a", "b"], ["b", "c", None, "d"], top=3) == ["a", "b", "c"]
    long = [f"k{i}" for i in range(25)]
    assert B.fill(long, ["new"]) == long


def test_describe_and_fill_gain():
    lists = {"m1": ["a", "b"], "m2": ["x", "x", "y"], "m3": ["p"]}
    answers = {"m1": "a", "m2": "y", "m3": "q"}
    d = B.describe(lists, answers)
    assert d["n"] == 3 and d["recall"] == pytest.approx(2 / 3) and d["acc1"] == pytest.approx(1 / 3)
    assert d["mrr"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert d["tidy_gain"] == pytest.approx((1 / 2 - 1 / 3) / 3) and d["lists_with_waste"] == 1 and d["short"] == 3
    assert d["rank_hist"] == {"0": 1, "1": 1, "3": 1}
    g = B.fill_gain(lists, {"m3": ["p", "q"]}, answers)
    assert g["other_has_missed_answer"] == 1 and g["up"] == 2 and g["down"] == 0  # m2 tidied, m3 filled
    assert g["gain"] == pytest.approx(((1 / 2 - 1 / 3) + 1 / 2) / 3)  # m2 is tidied too
