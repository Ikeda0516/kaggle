"""12-08 H-EXTLIB: exp/2026-12-08/extlib_sim.py follows the chain's Stage 7 matching and placing."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-08"))

import extlib_sim as S  # noqa: E402


def test_calc_cosine_identical_and_disjoint():
    m = np.array([100.0, 150.0, 200.0])
    i = np.array([1.0, 4.0, 9.0])
    c, n = S.calc_cosine(m, i, m.copy(), i.copy())
    assert abs(c - 1.0) < 1e-9 and n == 3
    c, n = S.calc_cosine(m, i, m + 1.0, i)
    assert c == 0.0 and n == 0


def test_calc_cosine_pairs_each_peak_once():
    c, n = S.calc_cosine(np.array([100.0]), np.array([1.0]), np.array([99.995, 100.005]), np.array([1.0, 1.0]))
    assert n == 1 and abs(c - np.sqrt(0.5)) < 1e-9


def test_prep_query_drops_peaks_above_the_precursor():
    m, i = S.prep_query([300.0, 100.0, 200.6, 0.0], [1.0, 2.0, 3.0, 4.0], 200.0)
    assert m.tolist() == [100.0] and i.tolist() == [2.0]


def test_place_follows_the_chain():
    keys = ["A", "B", "C", "D"]
    assert S.place(keys, "C", 0.85) == ["C", "A", "B", "D"]
    assert S.place(keys, "A", 0.85) == keys
    assert S.place(keys, "X", 0.85) == ["X", "A", "B", "C", "D"]
    assert S.place(keys, "C", 0.75) == ["A", "C", "B", "D"]
    assert S.place(keys, "B", 0.75) == keys
    assert S.place(keys, "X", 0.75) == ["A", "X", "B", "C", "D"]
    assert S.place(keys, "X", 0.70) == keys
    assert len(S.place([f"K{i}" for i in range(25)], "X", 0.9)) == 25


def test_refs_best_uses_the_window_and_the_mode():
    pk = {0: (np.array([50.0, 60.0, 70.0, 80.0]), np.array([1.0, 1.0, 1.0, 1.0])),
          1: (np.array([50.0, 60.0, 70.0, 80.0]), np.array([1.0, 1.0, 1.0, 1.0])),
          2: (np.array([50.0, 60.0, 70.0, 81.0]), np.array([1.0, 1.0, 1.0, 1.0]))}
    refs = S.Refs([300.0, 300.0, 300.001], [-1, 1, 1], ["NEG", "POS", "POS3"], lambda j: pk[j])
    q = [dict(mz=np.array([50.0, 60.0, 70.0, 80.0]), it=np.ones(4), prec=300.0, mode=1, nm=298.99)]
    c, n, smi, nm = refs.best(q)
    assert smi == "POS" and n == 4 and abs(c - 1.0) < 1e-9 and nm == 298.99
    q[0]["prec"] = 310.0
    assert refs.best(q)[2] is None


def test_rr():
    assert S.rr(["A", "B"], "B") == 0.5 and S.rr(["A"], "Z") == 0.0


def test_refs_best_skips_banned_keys():
    pk = {0: (np.array([50.0, 60.0, 70.0, 80.0]), np.ones(4)), 1: (np.array([50.0, 60.0, 70.0, 81.0]), np.ones(4))}
    refs = S.Refs([300.0, 300.0], [1, 1], ["ANS", "OTHER"], lambda j: pk[j], keys=["KANS", "KOTHER"])
    q = [dict(mz=np.array([50.0, 60.0, 70.0, 80.0]), it=np.ones(4), prec=300.0, mode=1, nm=298.99)]
    assert refs.best(q)[2] == "ANS"
    assert refs.best(q, k=3, banned={"KANS"})[2] == "OTHER"
