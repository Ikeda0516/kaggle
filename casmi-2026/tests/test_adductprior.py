"""11-26 H-ADDUCTPRIOR (PLAN.md): tools/adductprior.py learns which of the 10 test adducts a structure shows when its polarity is
measured, scores a candidate by the log-likelihood of the query's observed adduct set, and reorders the chain's 25 only inside a formula."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import adductprior as A


def test_labels_mask_unmeasured_polarity_and_ignore_other_adducts():
    df = pd.DataFrame(
        dict(
            inchikey14=["K1", "K1", "K1", "K2"],
            normalized_smiles=["CCO"] * 3 + ["CC(=O)O"],
            ionization_mode=["positive", "positive", "negative", "negative"],
            adduct=["[M+H]+", "[2M+Na]+", "[M-H]-", "[M+Cl]-"],
        )
    )
    lab = A.labels(df).set_index("ik14")
    y1 = lab.loc["K1", "y"]
    y2 = lab.loc["K2", "y"]
    i = {a: k for k, a in enumerate(A.ADDUCTS)}
    assert (
        y1[i["[M+H]+"]] == 1
        and y1[i["[M+Na]+"]] == 0
        and y1[i["[M-H]-"]] == 1
        and y1[i["[M+Cl]-"]] == 0
    )
    assert (
        y2[i["[M+Cl]-"]] == 1
        and y2[i["[M-H]-"]] == 0
        and np.isnan(y2[i["[M+H]+"]])
    )  # positive never measured -> masked


def test_query_obs_and_loglik_only_on_measured_polarity():
    te = pd.DataFrame(
        dict(
            molecule_id=["m"] * 2,
            adduct=["[M+H]+", "[M+Na]+"],
            ionization_mode=["positive"] * 2,
        )
    )
    obs = A.query_obs(te)["m"]
    i = {a: k for k, a in enumerate(A.ADDUCTS)}
    assert (
        obs[i["[M+H]+"]] == 1
        and obs[i["[M+NH4]+"]] == 0
        and np.isnan(obs[i["[M-H]-"]])
    )
    p = np.full(len(A.ADDUCTS), 0.5)
    p[i["[M+H]+"]] = 0.9
    ll = A.loglik(p, obs)
    assert np.isclose(
        ll, np.log(0.9) + np.log(0.5) + 4 * np.log(0.5)
    )  # 6 positive adducts, negatives ignored


def test_rerank_moves_only_inside_a_formula():
    L = [
        "A1",
        "B1",
        "A2",
        "C1",
        "A3",
    ]  # A* share a formula and hold slots 1, 3, 5
    form = {"A1": "F", "A2": "F", "A3": "F", "B1": "G", "C1": "H"}.get
    ll = {"A1": -5.0, "A2": 0.0, "A3": -1.0, "B1": 9.0, "C1": 9.0}.get
    out = A.rerank(L, ll, form, lam=1.0)
    assert out[1] == "B1" and out[3] == "C1"  # other formulas keep their slots
    assert out[0] == "A2" and set([out[2], out[4]]) == {"A1", "A3"}
    assert A.rerank(L, ll, form, lam=0.0) == L  # lam 0 = the chain
