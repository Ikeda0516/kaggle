import importlib.util
from pathlib import Path

import numpy as np
import pytest

s = importlib.util.spec_from_file_location("fine_oracle", Path(__file__).resolve().parents[1] / "exp/2026-12-13/fine_oracle.py")
F = importlib.util.module_from_spec(s)
s.loader.exec_module(F)


def test_the_fine_match_separates_what_the_bin_joins():
    a = F.peaks(np.array([43.0548, 100.0, 0.0]), np.array([1.0, 1.0, 0.0]))
    b = F.peaks(np.array([43.0184, 100.0]), np.array([1.0, 1.0]))
    assert F.tcos(a, b, 0.01) == pytest.approx(0.5) and F.tcos(a, b, 0.05) == pytest.approx(1.0) and F.tcos(a, a, 0.005) == pytest.approx(1.0)
    assert F.I.bcos(F.I.binned([43.0548, 100.0], [1, 1]), F.I.binned([43.0184, 100.0], [1, 1])) == pytest.approx(1.0)


def test_a_peak_is_used_once():
    a, b = F.peaks(np.array([50.0, 50.004]), np.array([1.0, 1.0])), F.peaks(np.array([50.002]), np.array([1.0]))
    assert F.tcos(a, b, 0.01) == pytest.approx(1 / np.sqrt(2))


def test_share_counts_ties_as_half():
    r = [dict(s=1, w=(0.5, 0.4)), dict(s=2, w=(0.5, 0.5))]
    assert F.share(r, "w")["share"] == 0.75
