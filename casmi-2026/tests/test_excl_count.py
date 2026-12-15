import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-10"))

from excl_count import conflicts, swapped  # noqa: E402


def test_swapped():
    assert swapped(["a", "b", "c"]) == ["b", "a", "c"]
    assert swapped(["a"]) == ["a"]


def test_no_sharing_is_zero():
    r = conflicts({"m1": ["a", "b"], "m2": ["c", "d"]}, {"m1": "a", "m2": "d"})
    assert r["groups"] == 0 and r["gain_oracle"] == 0 and r["gain_random"] == 0


def test_shared_top1_oracle_and_random():
    # m1 is right at 1, m2's answer is its rank 2: keeping m1 gains +0.5 for m2; keeping m2 loses 0.5 for m1
    r = conflicts({"m1": ["x", "p"], "m2": ["x", "q"]}, {"m1": "x", "m2": "q"})
    assert r["groups"] == 1 and r["mols_in_groups"] == 2 and r["right_at_1"] == 1 and r["right_at_2"] == 1
    assert abs(r["gain_oracle"] - 0.25) < 1e-12  # (+0.5) / 2 molecules
    assert abs(r["gain_random"] - 0.0) < 1e-12  # mean of +0.5 and -0.5


def test_top1_is_other_answer():
    r = conflicts({"m1": ["y", "x"], "m2": ["y", "z"]}, {"m1": "x", "m2": "y"})
    assert r["top1_is_other_answer"] == 1
