"""tools/mist_rr.py (11-18): MIST's input built for our spectra (subformula assignment, CLS token), scores and the rerank grid."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, cv2 as V, fprank as R, flare as FL, mist_rr as M
from test_fpmodel import fake_work


def test_formula_vec():
    v = M.formula_vec("C6H12O6")
    assert (
        v[M.E2I["C"]] == 6
        and v[M.E2I["H"]] == 12
        and v[M.E2I["O"]] == 6
        and v.sum() == 24
    )
    assert (
        M.formula_vec("C2H5N+") is None
        and M.formula_vec("C2H5Gd") is None
        and M.formula_vec("") is None
        and M.formula_vec(None) is None
    )
    assert M.formula_vec("CCl4")[M.E2I["Cl"]] == 4


def test_assignment_of_ethanol_fragments():
    ion = "[M+H]+"
    im = M.ION_MASS[ion]
    mh = 2 * 12 + 6 * M.MONO[1] + M.MONO[13] + im  # protonated ethanol
    c2h5 = 2 * 12 + 4 * M.MONO[1] + im  # C2H4 + H+
    out = M.assign(
        np.array([mh, c2h5, 100.0]), np.array([1.0, 0.5, 0.2]), "C2H6O", ion
    )
    assert len(out) == 2
    assert (
        out[0][1].tolist() == M.formula_vec("C2H6O").tolist()
        and out[1][1].tolist() == M.formula_vec("C2H4").tolist()
    )
    assert (
        M.assign(np.array([mh + 0.01]), np.array([1.0]), "C2H6O", ion) == []
    )  # 200 ppm off


def test_featurize_puts_the_cls_token_after_the_peaks():
    im = M.ION_MASS["[M+H]+"]
    mz = np.array([2 * 12 + 4 * M.MONO[1] + im, 0.0], np.float32)
    it = np.array([0.6, 0.0], np.float32)
    fv, io, iv, ty, n, ins = M.featurize(
        mz, it, 46.0419, "C2H6O", "[M+H]+", M.INSTR_QTOF
    )
    assert (
        n == 2
        and ty.tolist()[:3] == [0, 3, 0]
        and iv[1] == 1.0
        and abs(iv[0] - 1.0) < 1e-6
    )  # rel. intensity of the only peak = 1
    assert (
        fv[1].tolist() == M.formula_vec("C2H6O").tolist()
        and fv[0].tolist() == M.formula_vec("C2H4").tolist()
        and (fv[2:] == 0).all()
    )
    assert io[0] == io[1] == 0 and fv.shape == (M.W, 18)


def test_scores_and_grid():
    rows = np.array([[0, 0, 0], [0, 1, 0], [1, 2, 1]])
    cform = np.array([[0, 0, -1], [1, 1, 1]])
    probs = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    fps = {
        (0, 0): np.array([1, 0, 0, 0.0]),
        (0, 1): np.array([0, 1, 0, 0.0]),
        (0, 2): np.zeros(4),
        (1, 0): np.array([0, 0, 1, 0.0]),
        (1, 1): np.array([0, 1, 0, 0.0]),
        (1, 2): np.array([1, 1, 0, 0.0]),
    }
    s2 = M.mist_scores(probs, rows, cform, lambda j, t: fps[(j, t)])
    assert (
        s2[0, 0] == 1.0
        and s2[0, 1] == 0.0
        and np.isnan(s2[0, 2])
        and s2[1, 1] == 1.0
    )
    z = dict(
        mol=np.array(["m0", "m1"]),
        key=np.array(["b", "y"]),
        cand=np.array([[5, 6, 7], [8, 9, 10]]),
        s1=np.array([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]]),
        inw=np.ones((2, 3), bool),
        cand_key=np.array([["a", "b", "c"], ["x", "y", "z"]]),
    )
    g = M.rr_grid(z, s2, [0.0, float("inf")])
    assert (
        g[0, 0] == 0.5
        and abs(g[0, 1] - 1 / 3) < 1e-9
        and g[1].tolist() == [0.5, 1.0]
    )  # a candidate without a MIST score gets the mean (0.5 > b's 0)


def test_prep_and_score_end_to_end(tmp_path, monkeypatch):
    fake_work(tmp_path)
    for mod in (F, V, R, FL, M):
        monkeypatch.setattr(mod, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    st = pd.read_parquet(tmp_path / "structs.parquet")
    pool = pd.DataFrame(
        {
            "key": [f"P{i}" for i in range(10)],
            "smiles": ["C" * (i + 3) for i in range(10)],
            "mass": 46.0 + np.arange(10) * 1e-5,
        }
    )
    (tmp_path / "pool").mkdir()
    np.savez(
        tmp_path / "pool/db_v2.npz",
        **V.build_db(st, np.load(tmp_path / "fp_morgan2.npy"), pool, nproc=1),
    )
    pool.to_parquet(tmp_path / "pool/db_v2_structs.parquet")
    (tmp_path / "oof").mkdir()
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    R.main(
        [
            "train",
            "--tag",
            "fr0",
            "--d",
            "32",
            "--layers",
            "1",
            "--heads",
            "4",
            "--epochs",
            "1",
            "--bs",
            "8",
            "--k",
            "3",
        ]
    )
    M.main(["prep", "--first", "fr0", "--top", "64"])
    z = np.load(tmp_path / "mist_in/A.npz")
    n = len(z["lengths"])
    assert (
        n > 0
        and z["form_vec"].shape == (n, M.W, 18)
        and z["rows"].shape == (n, 3)
        and (z["types"][np.arange(n), z["lengths"] - 1] == 3).all()
    )
    (tmp_path / "out").mkdir()
    for name in ("A", "B"):
        k = len(np.load(tmp_path / f"mist_in/{name}.npz")["lengths"])
        np.savez(
            tmp_path / f"out/mist_out_{name}.npz",
            probs=np.random.default_rng(0)
            .random((k, 4096))
            .astype(np.float16),
        )
    M.main(["score", "--first", "fr0", "--probs", str(tmp_path / "out")])
    df = pd.read_parquet(tmp_path / "oof/mist_msg_aug_fr0_A.parquet")
    first = (
        V.eval_tag("fr0", "A", V.load_db(str(tmp_path)), window=(0.0, 2.0))
        .set_index("mol")
        .rr_narrow
    )
    assert np.allclose(
        df.set_index("mol")["rr_0.0"].reindex(first.index).values, first.values
    )
