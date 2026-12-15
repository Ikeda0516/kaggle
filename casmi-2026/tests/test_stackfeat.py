"""11-25 H-STACK-SUB: tools/stackfeat.py builds the chain's per-candidate features without answers (CV study and submission cell)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stackfeat as F

KEY = {
    "CCO": "K_ETOH",
    "OCC": "K_ETOH",
    "COC": "K_DME",
    "CCC": "K_PROP",
    "c1ccccc1": "K_BENZ",
}.get


def ev():
    ours = pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m1"],
            metric_key=["K_ETOH", "K_DME", "K_PROP"],
            baseline_rank=[1, 2, 0],
            main_rank=[1, 3, 2],
            prefusion_rank=[1, 2, 3],
            engine2_rank=[2, 1, 3],
            pubchem_rank=[1, 2, 3],
            library_max=[0.9, 0.1, 0.2],
            ice=[1.0, 2.0, 3.0],
            gl=[0.5, 0.5, 0.1],
            neural_cos=[0.3, 0.2, 0.1],
            neural_fp=[0.1, 0.1, 0.1],
            neural_score=[2.0, 1.0, 0.0],
            neural_std=[0.1, 0.1, 0.1],
            n_spectra=[3, 3, 3],
            n_adducts=[1, 1, 1],
        )
    )
    pub = ours[["molecule_id", "metric_key"]].assign(
        neural_cos=[0.5, 0.4, 0.3],
        neural_fp=0.2,
        neural_score=[1.0, 3.0, 2.0],
        neural_std=0.0,
    )
    return F.evidence(ours, pub)


def test_frame_rows_ranks_formula_and_variants():
    fin = {"m1": ["CCO", "COC", "CCC", "c1ccccc1"]}
    var = {"V0": {"m1": ["COC", "CCO"]}}
    d = F.frame(fin, ev(), var, KEY)
    assert list(d["rank"]) == [1, 2, 3, 4] and list(d["in_ev"]) == [1, 1, 1, 0]
    assert list(d["top1_formula"]) == [True, True, False, False] and list(
        d["n_same_formula"]
    ) == [2, 2, 1, 1]  # C2H6O isomers
    assert np.allclose(d["var_V0"], np.log([2, 1, 30, 30]))
    assert np.isclose(d["baseline_rank"][2], np.log(30)) and np.isclose(
        d["main_rank"][1], np.log(3)
    )  # rank 0 or missing -> 30
    assert (
        np.isclose(d["neural_score_pub"][1], 3.0)
        and np.isnan(d["ice"][3])
        and d["ice_r"][2] == 1.0
    )


def test_matrix_saved_order_na_flags_and_absent_columns():
    d = F.frame({"m1": ["CCO", "c1ccccc1"]}, ev(), {}, KEY)
    X = F.matrix(d, ["ice", "ice_na", "var_V9", "var_V9_na", "rank"])
    assert (
        X.shape == (2, 5)
        and list(X[:, 1]) == [0.0, 1.0]
        and list(X[:, 0]) == [1.0, 0.0]
    )
    assert (
        list(X[:, 2]) == [0.0, 0.0]
        and list(X[:, 3]) == [1.0, 1.0]
        and list(X[:, 4]) == [1.0, 2.0]
    )


def test_known_keys_reuse_the_chain_keys_and_fall_back():
    calls = []
    k = F.known_keys(
        pd.DataFrame(dict(smiles=["CCO"], metric_key=["K_ETOH"])),
        lambda s: calls.append(s) or "X",
    )
    assert k("CCO") == "K_ETOH" and k("COC") == "X" and calls == ["COC"]
