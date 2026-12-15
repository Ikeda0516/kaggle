"""Tests for exp/2026-12-09/s7sim.py (H-S7SIM)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp" / "2026-12-09"))
import s7sim as S  # noqa: E402


def test_greedy_cos_identical_and_one_to_one():
    m = np.array([100.0, 150.0, 200.0, 250.0])
    i = np.array([1.0, 0.5, 0.25, 0.1])
    c, k = S.greedy_cos(m, i, m, i)
    assert abs(c - 1.0) < 1e-9 and k == 4
    # two query peaks near one reference peak: only one may match
    c2, k2 = S.greedy_cos(np.array([100.0, 100.01]), np.array([1.0, 1.0]), np.array([100.005]), np.array([1.0]))
    assert k2 == 1 and c2 < 0.75


def _refs():
    mz = np.array([50.0, 60.0, 70.0, 80.0, 90.0])
    it = np.ones(5)
    prec = np.array([300.0, 300.001, 300.5])
    mode = np.array([1, -1, 1])
    refs = [(mz, it, "AAA", "C"), (mz, it, "BBB", "CC"), (mz, it, "CCC", "CCC")]
    return prec, mode, refs


def test_best_match_respects_mode_window_and_mass():
    prec, mode, refs = _refs()
    q = [dict(mz=np.array([50.0, 60.0, 70.0, 80.0, 90.0]), it=np.ones(5), prec=300.0, mode=1, nm=298.99)]
    c, k, key, smi = S.best_match(q, prec, mode, refs, lambda s: 298.99)
    assert key == "AAA" and k == 5 and c > 0.99  # negative-mode BBB and the far CCC are skipped
    # exact mass off by more than 15 ppm: rejected
    assert S.best_match(q, prec, mode, refs, lambda s: 299.5)[2] is None
    # fewer than K matched peaks: no match
    q2 = [dict(mz=np.array([50.0, 60.0, 70.0]), it=np.ones(3), prec=300.0, mode=1, nm=298.99)]
    assert S.best_match(q2, prec, mode, refs, lambda s: 298.99)[2] is None


def test_classify_tiers():
    assert S.classify(0.85, "A", "A") == "rank1_hit"
    assert S.classify(0.85, "B", "A") == "rank1_miss"
    assert S.classify(0.75, "A", "A") == "rank2_hit"
    assert S.classify(0.75, "B", "A") == "rank2_miss"
    assert S.classify(0.5, "A", "A") == "none"
    assert S.classify(0.9, None, "A") == "none"


def test_queries_and_summary():
    import pandas as pd

    t = pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m2"],
            ms2_mzs=[[100.0, 50.0, 400.0], [60.0], [70.0]],
            ms2_normalized_intensities=[[1.0, 0.5, 0.2], [1.0], [1.0]],
            precursor_mz=[301.0, 301.0, 299.0],
            adduct=["[M+H]+", "[M+Na]+", "[M-H]-"],
        )
    )
    q = S.queries_of(t)
    assert len(q["m1"]) == 2 and q["m2"][0]["mode"] == -1
    assert list(q["m1"][0]["mz"]) == [50.0, 100.0]  # sorted, 400 > precursor + 0.5 dropped
    assert abs(q["m1"][0]["nm"] - (301.0 - S.PROTON)) < 1e-9
    rows = [
        dict(answer_in_refs=True, action="rank1_hit"),
        dict(answer_in_refs=True, action="none"),
        dict(answer_in_refs=False, action="rank1_miss"),
    ]
    s = S.summarise(rows)
    assert s["answer_in_refs"] == dict(n=2, rank1_hit=1, none=1)
    assert s["answer_not_in_refs"] == dict(n=1, rank1_miss=1)
