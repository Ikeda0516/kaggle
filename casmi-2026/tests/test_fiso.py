"""exp/2026-12-07/fiso.py: the same-formula re-order (H-ISO)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("fiso", Path(__file__).parents[1] / "exp/2026-12-07/fiso.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def ent(f, c=None):
    return ["s", f] if c is None else ["s", f, c, c, c, c]


def test_group_slots_kept_and_sorted_by_score():
    e = [ent("A", 0.1), ent("B"), ent("A", 0.9), ent("C"), ent("A", 0.5)]
    o = F.reorder(e, 100.0, False, 2)
    assert o[1] == 1 and o[3] == 3          # other formulas stay
    assert [o[0], o[2], o[4]] == [2, 4, 0]  # A slots now by score
    assert sorted(o) == list(range(5))


def test_keep1_and_zero_lambda():
    e = [ent("A", 0.1), ent("A", 0.9), ent("A", 0.5)]
    assert F.reorder(e, 100.0, True, 2) == [0, 1, 2]
    assert F.reorder(e, 0.0, False, 2) == [0, 1, 2]


def test_small_lambda_keeps_rank_order_and_nan_ignored():
    e = [ent("A", 0.4), ent("A", 0.5), ent("A", float("nan")), ent("B", 1.0)]
    assert F.reorder(e, 0.01, False, 2) == [0, 1, 2, 3]
    assert F.reorder(e, 100.0, False, 2) == [1, 0, 2, 3]
