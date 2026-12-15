"""12-08 H-EV250: exp/2026-12-08/evdup.py's cosine of binned spectra."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-08")]

import evdup as D  # noqa: E402


def test_identical_spectra_have_cosine_one_and_the_precursor_is_dropped():
    a = D.vec([50.0, 80.0, 199.8], [1.0, 0.25, 1.0], 200.0)
    assert set(a) == {5000, 8000}
    assert D.cosine(a, a) == pytest.approx(1.0)


def test_disjoint_spectra_have_cosine_zero_and_empty_is_safe():
    a = D.vec([50.0], [1.0], 200.0)
    b = D.vec([60.0], [1.0], 200.0)
    assert D.cosine(a, b) == 0.0
    assert D.vec([], [], 200.0) == {}
    assert D.cosine({}, a) == 0.0


def test_summary_counts_copies():
    s = D.summary([1.0, 0.995, 0.5, 0.0])
    assert s["n"] == 4 and s["ge099"] == pytest.approx(0.5) and s["ge09"] == pytest.approx(0.5)
