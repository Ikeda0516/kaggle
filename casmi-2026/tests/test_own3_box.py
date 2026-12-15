import importlib.util
from pathlib import Path

import pytest

s = importlib.util.spec_from_file_location("own3_box", Path(__file__).resolve().parents[1] / "exp/2026-12-12/own3_box.py")
B = importlib.util.module_from_spec(s)
s.loader.exec_module(B)


def test_permute_keeps_rank1_tail_and_members():
    keys = [f"k{i}" for i in range(27)]
    v = [0.0] * 25
    v[7] = 9.0
    new = B.permute(keys, [v], 1.0)
    assert new[0] == "k0" and new[1] == "k7" and new[25:] == ["k25", "k26"] and sorted(new) == sorted(keys)
    assert B.permute(keys, [v], 0.0) == keys and B.permute(keys, [], 1.0) == keys
    assert B.permute(keys, [[1.0, 2.0]], 1.0) == keys  # a score vector of another length changes nothing
    assert B.permute(["a", "b", "c"], [[None, 1.0, 2.0]], 5.0) == ["a", "c", "b"]


def test_pick_prefers_small_w_on_a_tie():
    assert B.pick({("a", 0.1): 0.2, ("a", 0.2): 0.2, ("b", 0.2): 0.1}) == ("a", 0.1)
    assert B.pick({("a", 0.0): 0.0, ("a", 0.6): -0.1}) == ("a", 0.0)


@pytest.mark.parametrize(("d", "e", "ok"), [((0.002, 0.001), (0.0, 0.001), True), ((0.0005, 0.001), (0.0, 0.001), False), ((0.002, 0.001), (-0.002, 0.001), False)])
def test_verdict(d, e, ok):
    assert B.verdict(dict(diff=d[0], se=d[1]), dict(diff=e[0], se=e[1]))["passed"] is ok


def test_hard_pairs_counts_both_sides():
    rows = [("np3", "m", "N3", "x")]
    r = B.hard_pairs(rows, {("np3", "m"): ["a", "x", "b"]}, {"s": {"np3": {"m": [5.0, 1.0, 0.0]}}}, "s")
    assert r == dict(answer_below=0.0, n_below=1, answer_above=1.0, n_above=1)
