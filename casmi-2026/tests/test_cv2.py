"""tools/cv2.py (11-16, Trust CV v2 in PLAN.md): the class-2 scene with the public pool as the candidate DB, from saved predictions."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, cv2 as V
from test_fpmodel import fake_work, SMI


def test_order_narrow_first_then_the_rest():
    s = np.array([5.0, 9.0, 1.0, 7.0])
    ppm = np.array([0.5, 6.0, 1.0, -8.0])
    assert V.order(s, ppm, None).tolist() == [1, 3, 0, 2]  # the score alone
    assert V.order(s, ppm, (0.0, 2.0)).tolist() == [
        0,
        2,
        1,
        3,
    ]  # inside +-2 ppm first, each part by the score
    assert V.order(s, ppm, (6.0, 2.5)).tolist() == [
        1,
        3,
        0,
        2,
    ]  # the window is centred on the bias b


def test_build_db_merges_pool_and_train_without_duplicates(tmp_path):
    fake_work(tmp_path)
    pool = pd.DataFrame(
        {
            "key": ["K00", "K03", "P1", "P2"],
            "smiles": [SMI[0], SMI[3], "CCCCCC", "CCCCCCO"],
            "mass": [46.0, 46.0003, 46.0001, 46.0002],
        }
    )
    db = V.build_db(
        pd.read_parquet(tmp_path / "structs.parquet"),
        np.load(tmp_path / "fp_morgan2.npy"),
        pool,
        nproc=1,
    )
    assert (
        len(db["key"]) == 10
        and len(set(db["key"])) == 10
        and db["fp"].shape == (10, 256)
    )  # 8 train + 2 new pool structures
    assert (
        (db["train_row"][:8] == np.arange(8)).all()
        and (db["train_row"][8:] == -1).all()
        and list(db["key"][8:]) == ["P1", "P2"]
    )
    assert (
        db["key"].dtype.kind == "U"
    )  # plain strings: saved and loaded without pickle
    assert (db["fp"][8] == F.morgan_packed("CCCCCC")).all() and (
        db["fp"][:8] == np.load(tmp_path / "fp_morgan2.npy")
    ).all()


def test_eval_tag_ranks_over_the_wider_db(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    F.main(
        [
            "train",
            "--tag",
            "t0",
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
        ]
    )
    pool = pd.DataFrame(
        {
            "key": [f"P{i}" for i in range(40)],
            "smiles": ["C" * (i + 3) for i in range(40)],
            "mass": 46.0 + np.arange(40) * 1e-5,
        }
    )
    db = V.build_db(
        pd.read_parquet(tmp_path / "structs.parquet"),
        np.load(tmp_path / "fp_morgan2.npy"),
        pool,
        nproc=1,
    )
    out = V.eval_tag("t0", "A", db, work=str(tmp_path), window=(0.0, 2.0))
    assert (
        list(out.columns) == ["mol", "rr_wide", "rr_narrow", "n_cand"]
        and len(out) == 2
        and (out.n_cand == 48).all()
        and out.rr_wide.between(0, 1).all()
    )
    # with only the train structures as the DB, the 10 ppm ranking is tools/fpmodel.py's own S2 ranking
    own = (
        pd.read_parquet(tmp_path / "oof/fp_t0_A_S2.parquet")
        .set_index("mol")
        .rr
    )
    db0 = V.build_db(
        pd.read_parquet(tmp_path / "structs.parquet"),
        np.load(tmp_path / "fp_morgan2.npy"),
        pool.iloc[:0],
        nproc=1,
    )
    o0 = V.eval_tag("t0", "A", db0, work=str(tmp_path), window=None).set_index(
        "mol"
    )
    assert np.allclose(
        o0.rr_wide.reindex(own.index).values, own.values
    ) and np.allclose(o0.rr_wide.values, o0.rr_narrow.values)


def test_paired_judge():
    a = pd.Series([1.0, 0.5, 0.0, 1.0], index=list("wxyz"))
    b = pd.Series([0.5, 0.5, 0.0, 0.5], index=list("wxyz"))
    r = V.paired(a, b, tau=0.01, w=1.0)
    assert abs(r["d"] - 0.25) < 1e-9 and r["se"] > 0 and 0 < r["mu"] < r["d"]


def test_contrastive_model_scored_on_the_v2_db_and_judged_from_saved_files(
    tmp_path, monkeypatch, capsys
):
    import clmodel as C, cl2 as L

    fake_work(tmp_path)
    for mod in (F, V, C, L):
        monkeypatch.setattr(mod, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    pool = pd.DataFrame(
        {
            "key": [f"P{i}" for i in range(40)],
            "smiles": ["C" * (i + 3) for i in range(40)],
            "mass": 46.0 + np.arange(40) * 1e-5,
        }
    )
    (tmp_path / "pool").mkdir()
    np.savez(
        tmp_path / "pool/db_v2.npz",
        **V.build_db(
            pd.read_parquet(tmp_path / "structs.parquet"),
            np.load(tmp_path / "fp_morgan2.npy"),
            pool,
            nproc=1,
        ),
    )
    C.main(
        [
            "train",
            "--tag",
            "c0",
            "--d",
            "32",
            "--layers",
            "1",
            "--heads",
            "4",
            "--emb",
            "16",
            "--epochs",
            "1",
            "--bs",
            "8",
            "--k",
            "2",
        ]
    )
    C.main(
        [
            "train",
            "--tag",
            "c0db",
            "--d",
            "32",
            "--layers",
            "1",
            "--heads",
            "4",
            "--emb",
            "16",
            "--epochs",
            "1",
            "--bs",
            "8",
            "--k",
            "5",
            "--negdb",
        ]
    )  # H-CL2: negatives from the v2 DB
    assert json.load(open(tmp_path / "fp/c0db/result.json"))["A_S2"]["n"] == 2
    F.main(
        [
            "train",
            "--tag",
            "f0",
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
        ]
    )
    r = L.score("c0", work=str(tmp_path), window=(0.0, 2.0))
    assert (
        r["A"]["n"] == 2
        and r["A"]["n_cand"] == 48
        and 0 <= r["A"]["mrr_narrow"] <= 1
    )
    z = np.load(tmp_path / "fp/c0/cand2_A.npz", allow_pickle=False)
    assert (
        z["off"][-1] == len(z["row"]) == 96
        and np.abs(z["score"]).max() <= 1.0001
    )
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    V.main(["eval", "f0"])
    capsys.readouterr()
    V.main(["judge", "c0", "--vs", "f0"])
    out = capsys.readouterr().out
    assert "c0" in out and "adopt" in out


def test_eval_tag_with_logits_scores_by_the_inner_product(
    tmp_path, monkeypatch
):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    st = pd.read_parquet(tmp_path / "structs.parquet")
    fp = np.load(tmp_path / "fp_morgan2.npy")
    db = V.build_db(
        st, fp, pd.DataFrame({"key": [], "smiles": [], "mass": []}), nproc=1
    )
    bits = np.unpackbits(fp, axis=1).astype(np.float32)
    lg = np.stack(
        [bits[0] * 8 - 4, bits[5] * 8 - 4]
    )  # logits that spell structures 0 and 5
    (tmp_path / "fp/x").mkdir(parents=True)
    np.savez(
        tmp_path / "fp/x/pred_A.npz",
        mol=np.array(["A_K00", "A_K05"]),
        key=np.array(["K00", "K05"]),
        mass=np.array([46.0, 46.0005]),
        prob=np.full((2, 2048), 0.5, np.float32),
        logit=lg,
    )
    out = V.eval_tag("x", "A", db, work=str(tmp_path), window=None)
    assert out.rr_wide.tolist() == [1.0, 1.0]
    lg3 = np.full((2, 3, 2048), np.nan, np.float32)
    lg3[0, 0] = 0.0
    lg3[0, 1] = lg[0]
    lg3[1, 0] = lg[
        1
    ]  # an empty spectrum (all-zero logits) does not hide the good one
    np.savez(
        tmp_path / "fp/x/pred_A.npz",
        mol=np.array(["A_K00", "A_K05"]),
        key=np.array(["K00", "K05"]),
        mass=np.array([46.0, 46.0005]),
        prob=np.full((2, 2048), 0.5, np.float32),
        logit=lg3,
    )
    assert V.eval_tag(
        "x", "A", db, work=str(tmp_path), window=None
    ).rr_wide.tolist() == [1.0, 1.0]
