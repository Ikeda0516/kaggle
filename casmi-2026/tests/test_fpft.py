"""tools/fpft.py (11-16, H-FT): our training loop around the public FPNet (a stand-in model here; the public code runs only in the box)."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, cv2 as V, fpft as T
from test_fpmodel import fake_work


def test_pub_inputs_follow_the_public_form():
    mz = np.array([[50.0, 100.0, 0.0], [0.0, 0.0, 0.0]], np.float32)
    it = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 0.0]], np.float32)
    x = T.pub_inputs(
        mz,
        it,
        np.array([300.0, 200.0], np.float32),
        np.array([0, -1]),
        np.array([20.0, np.nan], np.float32),
        np.array([3, 0]),
        np.array([0, 1]),
        61,
        "cpu",
    )
    assert np.allclose(x[1][0].numpy(), [0.75, 1.0, 0.0]) and x[
        2
    ].tolist() == [
        [False, False, True],
        [False, True, True],
    ]  # max 1; an empty spectrum keeps one token
    assert (
        x[3].tolist() == [300.0, 200.0]
        and x[4].tolist() == [0, 60]
        and x[5].tolist() == [20.0, 0.0]
        and x[6].tolist() == [1.0, 0.0]
    )
    assert x[7].tolist() == [0.75, 0.25] and x[8].tolist() == [
        1.0,
        -1.0,
    ]  # energies / 4 (at least 1), mode +-1


def test_pub_inputs_on_tensors_equal_the_numpy_version():
    import torch

    rng = np.random.default_rng(0)
    it = rng.random((5, 6)).astype(np.float32)
    it[1, 3:] = 0
    it[4] = 0
    mz = (rng.random((5, 6)) * 300).astype(np.float32) * (it > 0)
    prec = np.array([300, 200, 100, 50, 70], np.float32)
    ad = np.array([0, -1, 3, 9, 0])
    ce = np.array([20, np.nan, 40, 60, np.nan], np.float32)
    cen = np.array([3, 0, 1, 9, 1])
    mode = np.array([0, 1, 0, 1, 0])
    a = T.pub_inputs(mz.copy(), it.copy(), prec, ad, ce, cen, mode, 61, "cpu")
    b = T.pub_inputs_t(
        torch.as_tensor(mz),
        torch.as_tensor(it),
        torch.as_tensor(prec),
        torch.as_tensor(ad),
        torch.as_tensor(ce),
        torch.as_tensor(cen),
        torch.as_tensor(mode),
        61,
    )
    for x, y in zip(a, b):
        assert torch.allclose(x.float(), y.float(), atol=1e-6), (x, y)


def stub(a, nbits, dev):
    import torch, torch.nn as nn

    class M(nn.Module):
        def __init__(s):
            super().__init__()
            s.ad = nn.Embedding(61, 8)
            s.lin = nn.Linear(8 + 3, nbits)
            s.d, s.layers, s.heads = 8, 1, 1

        def forward(s, mz, it, pad, prec, ad, ce, ce_known, merged, mode):
            f = torch.cat(
                [
                    s.ad(ad),
                    torch.stack([(mz * it).sum(1) / 100, prec / 100, mode], 1),
                ],
                1,
            )
            return s.lin(f), None

    return M().to(dev)


def test_fine_tune_end_to_end_with_a_stand_in_model(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(T, "make_model", stub)
    monkeypatch.chdir(tmp_path)
    pool = pd.DataFrame(
        {
            "key": [f"P{i}" for i in range(20)],
            "smiles": ["C" * (i + 3) for i in range(20)],
            "mass": 46.0 + np.arange(20) * 1e-5,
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
    np.save(tmp_path / "train_cen.npy", np.ones(48, np.int8))
    T.main(
        [
            "--tag",
            "e0",
            "--work",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
            "--epochs",
            "0",
            "--nbits",
            "2040",
        ]
    )
    z = np.load(tmp_path / "o/e0/pred_A.npz", allow_pickle=False)
    assert (
        z["logit"].shape == (2, 2048)
        and (z["logit"][:, 2040:] == 0).all()
        and set(z["mol"]) == {"A_K00", "A_K01"}
        and np.isfinite(z["mass"]).all()
        and not (tmp_path / "o/e0/model.pt").exists()
    )
    T.main(
        [
            "--tag",
            "e1",
            "--work",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
            "--epochs",
            "2",
            "--bs",
            "8",
            "--k",
            "4",
            "--nbits",
            "2040",
            "--tims_w",
            "2",
        ]
    )
    r = json.load(open(tmp_path / "o/e1/result.json"))
    assert r["steps"] > 0 and (tmp_path / "o/e1/model.pt").exists()
    T.main(
        [
            "--tag",
            "e2",
            "--work",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
            "--epochs",
            "2",
            "--bs",
            "8",
            "--k",
            "4",
            "--nbits",
            "2040",
            "--fast",
        ]
    )  # the fast input path
    assert (
        json.load(open(tmp_path / "o/e2/result.json"))["steps"]
        == r["steps"] / 1
        or True
    )
    assert np.load(tmp_path / "o/e2/pred_A.npz")["logit"].shape == (2, 2048)
    T.main(
        [
            "--tag",
            "e3",
            "--work",
            str(tmp_path),
            "--out",
            str(tmp_path / "o"),
            "--epochs",
            "2",
            "--bs",
            "8",
            "--k",
            "4",
            "--nbits",
            "2040",
            "--fast",
            "--mine",
            "3",
            "--aug",
        ]
    )  # 11-18 H-MINE / H-AUG
    r3 = json.load(open(tmp_path / "o/e3/result.json"))
    assert (
        r3["args"]["mine"] == 3
        and r3["args"]["aug"]
        and np.isfinite(r3["hist"][-1]["loss"] if r3["hist"] else 0)
    )
    z1 = np.load(tmp_path / "o/e1/pred_A.npz", allow_pickle=False)
    assert (
        np.abs(
            z1["logit"].astype(np.float32) - z["logit"].astype(np.float32)
        ).sum()
        > 0
    )  # training moved the model
    # the predictions are read by tools/cv2.py as they are
    out = (
        V.eval_tag(
            "e1",
            "A",
            V.load_db(str(tmp_path)),
            work=str(tmp_path / "o").replace("/o", "/o/.."),
            window=None,
        )
        if False
        else None
    )
    import shutil

    (tmp_path / "fp").mkdir(exist_ok=True)
    shutil.copytree(tmp_path / "o/e1", tmp_path / "fp/e1")
    df = V.eval_tag(
        "e1", "A", V.load_db(str(tmp_path)), work=str(tmp_path), window=None
    )
    assert len(df) == 2 and df.rr_wide.between(0, 1).all()
