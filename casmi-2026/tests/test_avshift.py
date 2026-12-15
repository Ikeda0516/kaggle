"""12-08 H-AV: the pure parts of exp/2026-12-08/avshift.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-08"))

import avshift  # noqa: E402


def test_structure_reads_ethanol_and_refuses_garbage():
    s = avshift.structure("CCO")
    assert s["heavy"] == 3 and s["n_O"] == 1 and s["n_N"] == 0
    assert s["o_per_c"] == pytest.approx(0.5)
    assert set(s) == set(avshift.STRUCT)
    assert avshift.structure("not a smiles") is None
    assert avshift.structure(None) is None


def test_spectrum_summaries():
    s = avshift.spectrum([100.0, 200.0, 0.0], [1.0, 1.0, 5.0], 300.0, "positive", "[M+H]+")
    assert s["log_peaks"] == pytest.approx(np.log1p(2))
    assert s["entropy"] == pytest.approx(np.log(2))
    assert s["top_share"] == pytest.approx(0.5)
    assert s["high_share"] == pytest.approx(0.5)  # 200 > 150
    assert s["mean_rel_mz"] == pytest.approx(0.5)
    assert s["pos"] == 1.0 and s["mh"] == 1.0 and s["na"] == 0.0


def test_spectrum_without_peaks_is_defined():
    s = avshift.spectrum([], [], 300.0, "negative", "[M-H]-")
    assert s["log_peaks"] == 0.0 and s["pos"] == 0.0 and s["mh"] == 0.0


def test_per_molecule_means_and_counts():
    a = avshift.spectrum([100.0], [1.0], 200.0, "positive", "[M+H]+")
    b = avshift.spectrum([100.0, 150.0], [1.0, 1.0], 200.0, "positive", "[M+Na]+")
    m = avshift.per_molecule([a, b])
    assert m["n_spectra"] == 2.0
    assert m["mh_share"] == pytest.approx(0.5) and m["na_share"] == pytest.approx(0.5)
    assert set(m) == set(avshift.SPEC)


def test_novelty_classes():
    cls, isnp = avshift.novelty(["A", "B", "C", "D"], other_lib={"A"}, pubchem={"B"}, nptab={"C", "A"})
    assert cls == [1, 2, 2, 3]
    assert isnp == [True, False, True, False]


def test_density_weights_sum_to_one_and_clip():
    p = np.array([0.5, 0.5, 0.9, 0.999999, 0.9])  # ratios 1, 1, 9, ~1e6, 9: the 75th percentile is 9
    w, ess = avshift.density_weights(p, clip_q=0.75)
    assert w.sum() == pytest.approx(1.0)
    assert w[3] == pytest.approx(w[2])
    assert w[2] == pytest.approx(9 * w[0])
    assert 1.0 <= ess <= 5.0


def test_av_auc_separates_an_obvious_shift():
    try:
        import lightgbm  # noqa: F401  (the local image lacks libgomp; DL-BoxII runs this test)
    except (ImportError, OSError):
        pytest.skip("lightgbm cannot load here")
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (200, 3)), rng.normal(3, 1, (100, 3))]
    y = np.r_[np.zeros(200), np.ones(100)]
    oof, auc, imp = avshift.av_auc(X, y)
    assert auc > 0.95 and len(oof) == 300 and imp.sum() == pytest.approx(1.0)
