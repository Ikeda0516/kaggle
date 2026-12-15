"""tools/fpmodel.py (11-16): features, the S2 ranking, and one tiny training run end to end on fake data (CPU)."""

import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fpmodel as F

SMI = [
    "CCO",
    "CC(=O)O",
    "c1ccccc1O",
    "CCN",
    "CCCCO",
    "OC(=O)c1ccccc1O",
    "CC(C)O",
    "CCOC(=O)C",
]


def test_features():
    a, b = F.morgan_packed("CCO"), F.morgan_packed("c1ccccc1O")
    assert (
        a.shape == (256,)
        and a.dtype == np.uint8
        and (a != b).any()
        and F.morgan_packed("not a smiles").sum() == 0
    )
    assert list(F.adduct_ids(["[M+H]+", "[M-H]-", "[2M+Na]+"])) == [0, 6, -1]
    assert list(
        F.instr_family(
            [
                "timsTOF",
                "LC-ESI-QTOF",
                "Orbitrap",
                None,
                "ion trap",
                float("nan"),
            ]
        )
    ) == [0, 1, 2, 3, 3, 3]
    assert F.neutral_masses(np.array([47.0491]), np.array([0], np.int8))[
        0
    ] == pytest.approx(46.0418, abs=1e-3)


def test_loglik_ranks_the_matching_fingerprint_first():
    bits = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]], np.float32)
    prob = np.array([0.9, 0.1, 0.8, 0.2], np.float32)
    assert np.argmax(F.loglik_scores(prob, bits)) == 0
    order = np.array([2, 0, 1])
    ms = np.array([100.0, 100.0005, 100.002])
    r = F.rank_s2(prob, 100.0005, ms, order, lambda c: bits[c])
    assert r[0] == 0 and set(r) == {0, 1, 2}


def test_model_forward_shapes():
    import torch

    m = F.build_model(d=32, layers=1, heads=4, nbits=64)
    mz = torch.rand(3, 8) * 300
    it = torch.rand(3, 8)
    it[0, 5:] = 0
    out = m(
        mz,
        it,
        torch.tensor([300.0, 200.0, 150.0]),
        torch.tensor([0, -1, 6]),
        torch.tensor([0, 0, 1]),
        torch.tensor([0, 3, 1]),
        torch.tensor([20.0, float("nan"), 35.0]),
    )
    assert out.shape == (3, 64) and torch.isfinite(out).all()


def fake_work(tmp):
    rng = np.random.default_rng(0)
    S = len(SMI)
    per = 6
    N = S * per
    K = 64
    st = pd.DataFrame(
        {
            "ik14c": [f"K{i:02d}" for i in range(S)],
            "smiles": SMI,
            "mass": 46.0 + np.arange(S) * 0.0001,
        }
    )  # all in one mass window
    st.to_parquet(tmp / "structs.parquet")
    np.save(
        tmp / "fp_morgan2.npy", np.stack([F.morgan_packed(s) for s in SMI])
    )
    np.save(
        tmp / "fp_morgan3_4096.npy",
        np.stack([F.morgan_packed(s, nbits=4096, radius=3) for s in SMI]),
    )
    struct = np.repeat(np.arange(S), per).astype(np.int32)
    MZ = np.zeros((N, K), np.float32)
    IT = np.zeros((N, K), np.float32)
    for i in range(N):
        MZ[i, :5] = 20 + struct[i] * 3 + np.arange(5) * 1.5
        IT[i, :5] = rng.random(5) + 0.1
    prec = (st.mass.values[struct] + 1.007276).astype(np.float32)
    np.savez(
        tmp / "specs64.npz",
        mz=MZ,
        it=IT,
        prec=prec,
        ce_mean=np.full(N, 20, np.float32),
        npk=np.full(N, 5, np.int16),
    )
    np.savez(
        tmp / "train_meta.npz",
        struct=struct,
        adduct=np.zeros(N, np.int8),
        mode=np.zeros(N, np.int8),
        instr=np.zeros(N, np.int8),
        ce=np.full(N, 20, np.float32),
        lib=np.zeros(N, np.int8),
    )
    (tmp / "cv").mkdir()
    for name, ks in (("A", [0, 1]), ("B", [2])):
        rows = np.where(np.isin(struct, ks))[0]
        pd.DataFrame(
            {
                "row": rows,
                "ik14c": st.ik14c.values[struct[rows]],
                "mol": name + "_" + st.ik14c.values[struct[rows]],
            }
        ).to_parquet(tmp / "cv" / f"queries_{name}.parquet")


def test_train_end_to_end_on_fake_data(tmp_path, monkeypatch):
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
            "2",
            "--bs",
            "8",
            "--lr",
            "1e-3",
        ]
    )
    res = json.load(open(tmp_path / "fp/t0/result.json"))
    assert (
        set(res) >= {"A_S2", "B_S2", "hist"}
        and res["A_S2"]["n"] == 2
        and res["B_S2"]["n"] == 1
    )
    assert (
        0 <= res["A_S2"]["mrr"] <= 1
        and (tmp_path / "oof/fp_t0_A_S2.parquet").exists()
    )
    z = np.load(tmp_path / "fp/t0/pred_A.npz", allow_pickle=False)
    assert (
        z["prob"].shape == (2, 2048)
        and z["prob"].dtype == np.float32
        and set(z["key"]) == {"K00", "K01"}
    )
    assert (
        F.eval_s2("t0", work=str(tmp_path))["A_S2"]["n"] == 2
    )  # from the saved predictions alone
    # the query structures are never trained on, nor used as validation
    d = F.Data()
    assert not np.isin(
        d.struct[np.concatenate([d.train_idx, d.val_idx])], [0, 1, 2]
    ).any()


def test_a_query_spectrum_without_a_neutral_mass_does_not_poison_its_molecule(
    tmp_path, monkeypatch
):
    fake_work(tmp_path)
    m = dict(np.load(tmp_path / "train_meta.npz"))
    q = pd.read_parquet(tmp_path / "cv/queries_A.parquet")
    m["adduct"][q.row.values[0]] = -1
    np.savez(
        tmp_path / "train_meta.npz", **m
    )  # one spectrum of K00 has an unknown adduct
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    F.main(
        [
            "train",
            "--tag",
            "t1",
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
    z = np.load(tmp_path / "fp/t1/pred_A.npz", allow_pickle=False)
    assert np.isfinite(z["prob"]).all() and np.isfinite(z["mass"]).all()


def test_other_fingerprint_and_timstof_weight(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    m = dict(np.load(tmp_path / "train_meta.npz"))
    m["instr"][:6] = 0
    m["instr"][6:] = 2
    np.savez(tmp_path / "train_meta.npz", **m)
    F.main(
        [
            "train",
            "--tag",
            "t2",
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
            "--fp",
            "morgan3_4096",
            "--tims_w",
            "3",
        ]
    )
    z = np.load(tmp_path / "fp/t2/pred_A.npz", allow_pickle=False)
    assert z["prob"].shape == (2, 4096)
    assert (
        F.eval_s2("t2", work=str(tmp_path))["B_S2"]["n"] == 1
    )  # eval alone finds the fingerprint kind in args.json


def test_query_set_c_is_scored_with_its_structures_in_the_candidate_db(
    tmp_path, monkeypatch
):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    smiC = ["CCCC(=O)O", "CC(C)CO"]
    massC = [46.0, 46.0002]  # inside the fake mass window
    n = 4
    MZ = np.zeros((n, 64), np.float32)
    IT = np.zeros((n, 64), np.float32)
    MZ[:, :3] = [20, 25, 30]
    IT[:, :3] = 0.5
    np.savez(
        tmp_path / "cv/queries_C.npz",
        mz=MZ,
        it=IT,
        prec=np.array(
            [m + 1.007276 for m in (46.0, 46.0, 46.0002, 46.0002)], np.float32
        ),
        ce=np.full(n, 20, np.float32),
        adduct=np.zeros(n, np.int8),
        mode=np.zeros(n, np.int8),
        mol=np.array(["C_X0", "C_X0", "C_X1", "C_X1"]),
        ik14c=np.array(["X0", "X0", "X1", "X1"]),
    )
    pd.DataFrame(
        {"ik14c": ["X0", "X1"], "smiles": smiC, "mass": massC}
    ).to_parquet(tmp_path / "cv/structs_C.parquet")
    np.save(
        tmp_path / "cv/fp_C_morgan2.npy",
        np.stack([F.morgan_packed(s) for s in smiC]),
    )
    F.main(
        [
            "train",
            "--tag",
            "t3",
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
    res = json.load(open(tmp_path / "fp/t3/result.json"))
    assert (
        res["C_S2"]["n"] == 2 and res["C_S2"]["hit25"] == 1.0
    )  # the answers are candidates (S2), ranked somewhere
