"""11-27 Trust CV v3: exp/2026-11-27/v3check.py scores the submitted post-processing cells on a chain's CV files."""

import importlib.util, os
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem

R = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "v3check", R / "exp/2026-11-27/v3check.py"
)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def k14(s):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]


def test_rr_of_reads_the_first_25_and_ignores_unknown_molecules(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame(
        dict(
            molecule_id=["m1", "m2", "m3", "x"],
            smiles=["CCO;COC", "COC;CCC;CCO", "CCC", "CCO"],
        )
    ).to_csv(p, index=False)
    ans = {"m1": k14("CCO"), "m2": k14("CCO"), "m3": k14("CCO")}
    r = V.rr_of(p, ans, k14)
    assert r.to_dict() == {"m1": 1.0, "m2": 1 / 3, "m3": 0.0}


def test_paired_and_weighted():
    rng = np.random.default_rng(0)
    m, se = V.paired([0.0, 0.0, 1.0, 1.0], rng)
    assert m == 0.5 and 0.1 < se < 0.4
    t = pd.DataFrame(
        dict(
            set=["A1", "A1", "A2", "A2", "C3", "C3"],
            rr_chain=[1, 1, 0, 0, 0, 0.5],
            rr_x=[1, 1, 1, 0, 0, 0.5],
        )
    )
    w, se = V.weighted(t, "rr_x", rng)
    assert abs(w - 0.45 * 0.5) < 1e-12 and se > 0
    assert (
        V.weighted(t[t.set != "C3"], "rr_x", rng) is None
    )  # not a cv2 set: no weighted number


def test_run_post_npblock_puts_the_np_key_first_inside_rank1s_formula(
    tmp_path,
):
    W = str(tmp_path / "w")
    os.makedirs(f"{W}/input/casmi-np-keys")
    pd.DataFrame(dict(k=[k14("COC")])).to_parquet(
        f"{W}/input/casmi-np-keys/np_keys.parquet"
    )
    pd.DataFrame(dict(molecule_id=["m1"], smiles=["CCO;COC;CCC"])).to_csv(
        f"{W}/submission.csv", index=False
    )
    assert V.run_post(W, "npblock")
    assert pd.read_csv(f"{W}/submission.csv").smiles[0] == "COC;CCO;CCC"
    assert (
        pd.read_csv(f"{W}/submission_before_post.csv").smiles[0]
        == "CCO;COC;CCC"
    )


def test_run_post_reports_a_skipped_cell(tmp_path):
    W = str(tmp_path / "w")
    os.makedirs(f"{W}/input")  # no np_keys.parquet: the cell skips itself
    pd.DataFrame(dict(molecule_id=["m1"], smiles=["CCO;COC"])).to_csv(
        f"{W}/submission.csv", index=False
    )
    assert V.run_post(W, "nplast") is False
    assert pd.read_csv(f"{W}/submission.csv").smiles[0] == "CCO;COC"
