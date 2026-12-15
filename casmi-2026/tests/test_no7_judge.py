"""12-09 H-NO7: exp/2026-12-09/no7_judge.py (the registered rule for the chain with Stage 7 inert)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09")]

import no7_judge as J  # noqa: E402


def test_verdict():
    assert J.verdict(dict(diff=0.004, se=0.002), dict(diff=-0.001, se=0.002)) == (True, True, True)
    assert J.verdict(dict(diff=0.001, se=0.002), dict(diff=0.0, se=0.002)) == (False, True, False)
    assert J.verdict(dict(diff=0.004, se=0.002), dict(diff=-0.005, se=0.002)) == (True, False, False)


def test_paired():
    p = J.paired([1.0, 0.5, 0.0], [0.5, 0.5, 0.5])
    assert p["n"] == 3 and p["diff"] == pytest.approx(0.0) and p["better"] == 1 and p["worse"] == 1
    assert p["se"] == pytest.approx(0.5 / 3**0.5)


def test_drop_multiplex_only_np3():
    rows = [("np3", "m1", "N2", "A"), ("np3", "m2", "N2", "B"), ("np2b2f", "m1", "N2", "C")]
    assert J.drop_multiplex(rows, {"m1": True, "m2": False}) == [("np3", "m2", "N2", "B"), ("np2b2f", "m1", "N2", "C")]
