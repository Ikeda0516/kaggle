"""tools/metric.py: the official CASMI metric (competition/code/metric/casmi-mean-reciprocal-rank.ipynb), with its doctest cases."""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import metric as M


def test_rdkit_is_the_metric_version():
    import rdkit

    assert rdkit.__version__ == "2026.03.3"


def test_mrr_basic_and_first_hit_only():
    sol = {"m_1": "CCO", "m_2": "c1ccccc1"}
    assert M.mrr(
        sol, {"m_1": ["CCO", "CC(=O)O"], "m_2": ["CC(=O)O", "c1ccccc1"]}
    ) == pytest.approx(0.75)
    assert M.mrr(
        sol, {"m_1": ["CC(=O)O"], "m_2": ["c1ccccc1"] * 3}
    ) == pytest.approx(0.5)


def test_stereo_is_free_also_where_it_pins_a_tautomer():
    assert M.mrr({"m_1": "C[C@H](N)C(=O)O"}, {"m_1": ["CC(N)C(=O)O"]}) == 1.0
    assert (
        M.mrr(
            {"m_1": "C=C(C)C1CCC2CCC(=O)C=C2C1"},
            {"m_1": ["C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"]},
        )
        == 1.0
    )
    assert (
        M.ik14("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O")
        == M.ik14("OCC1OC(O)C(O)C(O)C1O")
        == "WQZGKKKJIJFFOK"
    )


def test_missing_molecule_scores_zero_and_bad_smiles_is_a_miss():
    sol = {"m_1": "CCO", "m_2": "c1ccccc1"}
    assert M.mrr(sol, {"m_1": ["not a molecule", "CCO"]}) == pytest.approx(
        0.25
    )
    assert M.ik14("not a molecule") is None and M.ik14(None) is None


def test_submission_checks():
    with pytest.raises(ValueError, match="At most 25"):
        M.check_submission({"m_1": ["CCO"] * 26})
    with pytest.raises(ValueError, match="No guesses"):
        M.check_submission({"m_1": []})
    M.check_submission({"m_1": ["CCO"] * 25})


def test_mrr_from_keys_matches_mrr():
    sol = {"m_1": "CCO", "m_2": "c1ccccc1", "m_3": "CC(=O)O"}
    sub = {"m_1": ["CC", "CCO"], "m_2": ["c1ccccc1"], "m_3": ["C"]}
    keys = {k: [M.ik14(s) for s in v] for k, v in sub.items()}
    assert (
        M.mrr_from_keys({k: M.ik14(v) for k, v in sol.items()}, keys)
        == pytest.approx(M.mrr(sol, sub))
        == pytest.approx(0.5)
    )
    per = M.rr_from_keys({k: M.ik14(v) for k, v in sol.items()}, keys)
    assert per == {"m_1": 0.5, "m_2": 1.0, "m_3": 0.0}
