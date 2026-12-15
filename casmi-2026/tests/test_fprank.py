"""tools/fprank.py (11-16, H-RANK in PLAN.md): the mass-window ranking loss on f.z with negatives from the v2 candidate DB."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, cv2 as V, fprank as R
from test_fpmodel import fake_work, SMI


def test_negatives_from_the_window_never_the_positive_never_a_banned_row():
    mass = np.concatenate(
        [300.0 + np.arange(30) * 1e-5, [500.0, 500.00001, 700.0]]
    )
    allowed = np.ones(33, bool)
    allowed[[3, 4]] = False
    S = R.NegSampler(mass, allowed, k=6, seed=0)
    pos = np.array([0, 5, 10])
    neg = S.draw(pos)
    assert (
        neg.shape == (3, 6)
        and (neg < 30).all()
        and not np.isin(neg, [3, 4]).any()
        and not (neg == pos[:, None]).any()
    )
    many = S.draw(np.zeros(3000, int))
    assert set(np.unique(many)) == set(range(1, 30)) - {3, 4}
    # a small window (2 structures at 500): half of the draws are random decoys from the whole DB, still never the positive / banned
    n2 = S.draw(np.full(2000, 30))
    assert (
        (n2[:, :3] == 31).all()
        and len(np.unique(n2[:, 3:])) > 10
        and not np.isin(n2, [3, 4, 30]).any()
    )
    # a positive that is itself banned from the pool (a validation structure) still gets negatives
    assert S.draw(np.array([3])).shape == (1, 6)


def test_rank_loss_prefers_the_matching_fingerprint():
    import torch

    packed = np.packbits(
        np.array(
            [
                [1, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 0, 0, 0],
            ],
            np.uint8,
        ),
        axis=1,
    )
    FP = torch.as_tensor(packed)
    cand = torch.tensor([[0, 1, 2]])
    z_good = torch.tensor([[5.0, 5.0, -5.0, -5.0, 0, 0, 0, 0]])
    z_bad = torch.tensor([[-5.0, -5.0, 5.0, 5.0, 0, 0, 0, 0]])
    lg, bits = R.rank_loss(z_good, FP, cand)
    lb, _ = R.rank_loss(z_bad, FP, cand)
    assert (
        lg.item() < 0.01 < lb.item()
        and bits.shape == (1, 3, 8)
        and bits[0, 0].tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    )


def test_train_end_to_end_on_fake_data(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(V, "D", str(tmp_path))
    monkeypatch.setattr(R, "D", str(tmp_path))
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
    (tmp_path / "oof").mkdir()
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    R.main(
        [
            "train",
            "--tag",
            "r0",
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
            "--k",
            "5",
            "--curve",
        ]
    )
    cur = json.load(open(tmp_path / "fp/r0/curve.json"))
    assert (
        len(cur) == 2
        and cur[0]["v2"]["A"]["n"] == 2
        and "mrr_narrow" in cur[1]["v2"]["B"]
    )
    res = json.load(open(tmp_path / "fp/r0/result.json"))
    assert (
        set(res) >= {"A_S2", "B_S2", "v2", "hist"}
        and res["v2"]["A"]["n"] == 2
        and 0 <= res["v2"]["A"]["mrr_narrow"] <= 1
        and res["v2"]["A"]["n_cand"] == 48
    )
    z = np.load(tmp_path / "fp/r0/pred_A.npz", allow_pickle=False)
    assert z["prob"].shape == (2, 2048)
    s = np.load(tmp_path / "fp/r0/spec_A.npz", allow_pickle=False)
    assert (
        s["logit"].shape == (12, 2048)
        and s["logit"].dtype == np.float16
        and len(s["mol"]) == 12
        and set(s["mol"]) == {"A_K00", "A_K01"}
    )
    assert (tmp_path / "oof/cv2_r0_A_S2.parquet").exists() and (
        tmp_path / "oof/fp_r0_A_S2.parquet"
    ).exists()
    # the negative pool: no query structure (rows 0-2 are A and B), nothing else banned in the fake data
    d = F.Data()
    db = V.load_db(str(tmp_path))
    ok = R.allowed_rows(d, db)
    assert not ok[[0, 1, 2]].any() and ok[3:8].all() and ok[8:].all()


def test_merge_peaks_sums_close_peaks_and_keeps_the_form():
    a_mz = np.array([100.0, 200.0, 0, 0], np.float32)
    a_it = np.array([0.6, 0.8, 0, 0], np.float32)  # intensities 0.36, 0.64
    b_mz = np.array([100.001, 300.0, 0, 0], np.float32)
    b_it = np.array([1.0, 0.0, 0, 0], np.float32)  # intensity 1.0 at ~100
    mz, it = R.merge_peaks([a_mz, b_mz], [a_it, b_it], k=4)
    assert (
        mz[2:].tolist() == [0, 0]
        and abs(mz[0] - 100.0007) < 1e-3
        and mz[1] == 200.0
        and abs(np.linalg.norm(it) - 1) < 1e-6
    )
    assert np.allclose(it[:2] ** 2, np.array([1.36, 0.64]) / 2.0, atol=1e-6)
    mz, it = R.merge_peaks([a_mz, b_mz], [a_it, b_it], k=1)
    assert abs(mz[0] - 100.0007) < 1e-3 and it[0] == 1.0 and mz.shape == (1,)
    z, w = R.merge_peaks(
        [np.zeros(4, np.float32)], [np.zeros(4, np.float32)], k=4
    )
    assert not z.any() and not w.any()


def test_groups_give_peers_of_the_same_structure_and_mode():
    struct = np.array([0, 0, 0, 1, 1, 2])
    mode = np.array([0, 0, 1, 0, 0, 0])
    G = R.Groups(struct, mode, np.arange(6))
    rng = np.random.default_rng(0)
    assert (
        G.peers(0, rng) == [1]
        and G.peers(2, rng) == []
        and G.peers(5, rng) == []
        and G.peers(3, rng) == [4]
    )


def test_merge_training_and_merged_inference(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(V, "D", str(tmp_path))
    monkeypatch.setattr(R, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import clmodel as C

    monkeypatch.setattr(C, "D", str(tmp_path))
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
        **V.build_db(
            pd.read_parquet(tmp_path / "structs.parquet"),
            np.load(tmp_path / "fp_morgan2.npy"),
            pool,
            nproc=1,
        ),
    )
    (tmp_path / "oof").mkdir()
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    R.main(
        [
            "train",
            "--tag",
            "m0",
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
            "--merge_p",
            "0.9",
        ]
    )
    res = json.load(open(tmp_path / "fp/m0/result.json"))
    assert (
        res["v2_merged"]["A"]["n"] == 2
        and 0 <= res["v2_merged"]["A"]["mrr_narrow"] <= 1
    )
    z = np.load(tmp_path / "fp/m0__mg/pred_A.npz", allow_pickle=False)
    assert (
        z["logit"].shape == (2, 2048)
        and np.isfinite(z["logit"]).all()
        and np.abs(z["logit"]).sum() > 0
    )


def test_fast_path_trains(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(V, "D", str(tmp_path))
    monkeypatch.setattr(R, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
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
        **V.build_db(
            pd.read_parquet(tmp_path / "structs.parquet"),
            np.load(tmp_path / "fp_morgan2.npy"),
            pool,
            nproc=1,
        ),
    )
    (tmp_path / "oof").mkdir()
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    R.main(
        [
            "train",
            "--tag",
            "q0",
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
            "--k",
            "3",
            "--fast",
        ]
    )
    res = json.load(open(tmp_path / "fp/q0/result.json"))
    assert (
        res["v2"]["A"]["n"] == 2
        and len(res["hist"]) == 2
        and np.isfinite(res["hist"][-1]["train"])
    )


def test_mine_keeps_the_hardest_and_random_ones_never_the_positive():
    import torch

    rng = np.random.default_rng(0)
    FP = torch.as_tensor(rng.integers(0, 256, (50, 4), dtype=np.uint8))
    z = torch.randn(3, 32)
    pos = np.array([0, 1, 2])
    neg = np.stack([rng.permutation(np.arange(3, 50))[:12] for _ in range(3)])
    c = R.mine(z, FP, pos, neg, k=4, frac=0.5).numpy()
    assert c.shape == (3, 5) and (c[:, 0] == pos).all()
    sh = torch.arange(7, -1, -1, dtype=torch.uint8)
    for b in range(3):
        sc = (
            (
                ((FP[torch.as_tensor(neg[b])].unsqueeze(-1) >> sh) & 1)
                .flatten(-2)
                .half()
                @ z[b].half()
            )
            .float()
            .numpy()
        )
        hard = set(neg[b][np.argsort(-sc, kind="stable")[:2]])
        assert hard <= set(c[b, 1:])
        assert (
            len(set(c[b, 1:])) == 4
            and set(c[b, 1:]) <= set(neg[b])
            and pos[b] not in c[b, 1:]
        )
    assert (
        R.mine(z, FP, pos, neg, k=4, frac=0.0).numpy()[:, 1:] == neg[:, :4]
    ).all()  # frac 0 = the first random draws


def test_augment_keeps_the_form_and_the_top_peak():
    import torch

    mz = torch.tensor([[100.0, 150.0, 200.0, 0.0], [50.0, 60.0, 0.0, 0.0]])
    it = torch.tensor([[0.6, 0.8, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    x = (
        mz,
        it,
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
        torch.zeros(2),
    )
    y = R.augment(x, np.random.default_rng(0), p_drop=0.9, it_sd=0.3, ppm_sd=5)
    assert (
        torch.allclose(y[1].norm(dim=1), torch.ones(2), atol=1e-5)
        and (y[1][it == 0] == 0).all()
        and (y[0][y[1] == 0] == 0).all()
    )
    assert (
        y[1][0, 1] > 0 and y[1][1, 0] > 0
    )  # the most intense peak is never dropped
    assert (
        torch.allclose(y[0][0, 1], torch.tensor(150.0), rtol=1e-4)
        and len(y) == 7
    )


def test_mine_and_augment_train_end_to_end(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(V, "D", str(tmp_path))
    monkeypatch.setattr(R, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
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
        **V.build_db(
            pd.read_parquet(tmp_path / "structs.parquet"),
            np.load(tmp_path / "fp_morgan2.npy"),
            pool,
            nproc=1,
        ),
    )
    (tmp_path / "oof").mkdir()
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    R.main(
        [
            "train",
            "--tag",
            "q1",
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
            "--k",
            "3",
            "--mine",
            "3",
            "--aug",
            "--fast",
        ]
    )
    res = json.load(open(tmp_path / "fp/q1/result.json"))
    assert (
        res["args"]["mine"] == 3
        and res["args"]["aug"]
        and np.isfinite(res["hist"][-1]["train"])
    )


def test_isomer_negatives_and_temperature_train_end_to_end(
    tmp_path, monkeypatch
):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(V, "D", str(tmp_path))
    monkeypatch.setattr(R, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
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
        **V.build_db(
            pd.read_parquet(tmp_path / "structs.parquet"),
            np.load(tmp_path / "fp_morgan2.npy"),
            pool,
            nproc=1,
        ),
    )
    (tmp_path / "oof").mkdir()
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    R.main(
        [
            "train",
            "--tag",
            "q2",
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
            "--k",
            "4",
            "--iso_frac",
            "0.5",
            "--temp",
            "0.5",
            "--fast",
        ]
    )
    res = json.load(open(tmp_path / "fp/q2/result.json"))
    assert res["args"]["iso_frac"] == 0.5 and np.isfinite(
        res["hist"][-1]["train"]
    )


def test_temperature_scales_the_loss_only():
    import torch

    FP = torch.as_tensor(
        np.random.default_rng(0).integers(0, 256, (6, 2), dtype=np.uint8)
    )
    z = torch.randn(2, 16)
    cand = torch.as_tensor([[0, 1, 2], [3, 4, 5]])
    l1, _ = R.rank_loss(z, FP, cand)
    l2, _ = R.rank_loss(z, FP, cand, 2.0)
    l3, _ = R.rank_loss(z / 2.0, FP, cand)
    assert torch.allclose(l2, l3) and not torch.allclose(l1, l2)
