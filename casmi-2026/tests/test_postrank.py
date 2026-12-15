"""tools/postrank.py (11-16, H-POST1): post-processing of a submission's candidate lists."""

import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import postrank as P


def test_molecule_masses_from_the_test_rows():
    t = pd.DataFrame(
        {
            "molecule_id": ["m1", "m1", "m1", "m2", "m3"],
            "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-", "[weird]+"],
            "precursor_mz": [
                301.007276,
                322.989218,
                301.107276,
                199.0 - 1.007276,
                100.0,
            ],
        }
    )
    M = P.molecule_masses(t)
    assert (
        M["m1"] == pytest.approx(300.0, abs=1e-6)
        and M["m2"] == pytest.approx(199.0, abs=1e-6)
        and np.isnan(M["m3"])
    )  # the median; an unknown adduct gives no mass


def test_window_first_keeps_each_parts_order():
    # ethanol 46.0419, methyl formate / acetic acid 60.0211, dimethyl ether 46.0419
    c = ["CC(=O)O", "CCO", "COC=O", "COC", "not a smiles"]
    out = P.window_first(c, 46.04186, b=0.0, W=5.0)
    assert out == ["CCO", "COC", "CC(=O)O", "COC=O", "not a smiles"]
    assert (
        P.window_first(c, float("nan"), 0.0, 5.0) == c
        and P.window_first([], 46.0, 0.0, 5.0) == []
    )
    m = 46.04186 * (1 + 10e-6)
    assert (
        P.window_first(c, m, b=-10.0, W=1.0)[:2] == ["CCO", "COC"]
        and P.window_first(c, m, b=0.0, W=1.0) == c
    )


def test_apply_to_a_submission(tmp_path):
    sub = pd.DataFrame(
        {"molecule_id": ["m1", "m2"], "smiles": ["CC(=O)O;CCO", "CCO;CC(=O)O"]}
    )
    out = P.apply(sub, {"m1": 46.04186, "m2": float("nan")}, b=0.0, W=5.0)
    assert out.smiles.tolist() == ["CCO;CC(=O)O", "CCO;CC(=O)O"] and list(
        out.columns
    ) == ["molecule_id", "smiles"]
