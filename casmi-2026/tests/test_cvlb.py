"""12-08 H-CVLB: the pure parts of exp/2026-12-08/cvlb.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-08"))

import cvlb  # noqa: E402


def test_wsd_matches_the_plain_sd_with_equal_weights():
    d = np.array([0.0, 1.0, 0.5, 0.25])
    w = np.full(4, 0.25)
    assert cvlb.wsd(d, w) == pytest.approx(d.std())


def test_wsd_follows_the_weights():
    d = np.array([0.0, 1.0])
    assert cvlb.wsd(d, np.array([1.0, 0.0])) == 0.0
    assert cvlb.wsd(d, np.array([0.5, 0.5])) == pytest.approx(0.5)


def test_ranks_average_ties():
    assert list(cvlb.ranks([3, 1, 3, 2])) == [3.5, 1.0, 3.5, 2.0]


def test_spearman_is_one_for_monotone_and_minus_one_for_reversed():
    x = [0.1, 0.2, 0.3, 0.5]
    assert cvlb.spearman(x, [1, 2, 3, 9]) == pytest.approx(1.0)
    assert cvlb.spearman(x, [9, 3, 2, 1]) == pytest.approx(-1.0)


def test_pearson_constant_side_is_nan():
    assert np.isnan(cvlb.pearson([1, 1, 1], [1, 2, 3]))


def test_pair_z_is_zero_when_public_agrees():
    assert cvlb.pair_z(0.01, 0.002, 0.01, 0.005) == 0.0
    assert cvlb.pair_z(0.01, 0.0, -0.01, 0.01) < -1.9


def test_sim_public_shapes_rounding_and_weights():
    rr = np.array([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    w = np.array([0.5, 0.5, 0.0, 0.0])
    s = cvlb.sim_public(rr, w, npub=50, sims=20, seed=1)
    assert s.shape == (20, 2)
    assert (s[:, 1] == 1.0).all()
    assert np.allclose(s, np.round(s, 3))
    s2 = cvlb.sim_public(rr, np.array([1.0, 0.0, 0.0, 0.0]), npub=10, sims=5)
    assert (s2[:, 0] == 1.0).all()


def test_order_agreement_counts_ties_as_half():
    truth = np.array([0.6, 0.5])
    sim = np.array([[0.6, 0.5], [0.5, 0.6], [0.5, 0.5], [0.7, 0.1]])
    a = cvlb.order_agreement(sim, truth)
    assert a[(0, 1)] == pytest.approx((2 + 0.5) / 4)


def test_order_agreement_skips_equal_truth():
    assert cvlb.order_agreement(np.zeros((3, 2)), np.array([0.5, 0.5])) == {}


def test_parse_reads_quality_and_options():
    pool, opt = cvlb.parse(["n523snap=0.523", "n521a=0.521:title", "--npub=120"])
    assert pool == [("n523snap", 0.523, "sub"), ("n521a", 0.521, "title")]
    assert opt == {"npub": "120"}


def test_parse_refuses_a_tag_twice():
    with pytest.raises(SystemExit):
        cvlb.parse(["a=0.5", "a=0.6"])


def test_external_weights_normalise_and_default_to_zero():
    rows = [("np3", "m1", "N2", "K1"), ("nkf", "m2", "C3", "K2"), ("nkf", "m3", "C3", "K3")]
    w = cvlb.external_weights({"np3|m1": 3.0, "nkf|m2": 1.0}, rows)
    assert list(w) == [0.75, 0.25, 0.0]


def test_external_weights_refuse_all_zero():
    with pytest.raises(SystemExit):
        cvlb.external_weights({}, [("np3", "m1", "N2", "K1")])
