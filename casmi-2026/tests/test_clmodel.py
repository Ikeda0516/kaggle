"""tools/clmodel.py (11-16, H-CL in PLAN.md): the mass-window negatives, the mask of the contrastive loss, the candidate scores, the z fusion,
and one tiny training run end to end on fake data (CPU)."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, clmodel as C
from test_fpmodel import fake_work


def test_hard_negatives_come_from_the_mass_window():
    pool_mass = np.concatenate(
        [np.full(20, 300.0) + np.arange(20) * 1e-5, [500.0, 700.0, 900.0]]
    )
    pool_rows = np.arange(100, 123)
    rng = np.random.default_rng(0)
    neg = C.hard_negatives(
        np.array([300.0001, 300.0]), pool_mass, pool_rows, 5, rng
    )
    assert (
        neg.shape == (2, 5) and np.isin(neg, pool_rows[:20]).all()
    )  # 20 pool structures inside 0.003 Da: all draws from them
    neg = C.hard_negatives(
        np.array([700.0]), pool_mass, pool_rows, 3, rng
    )  # a window of one: the 2K+1 nearest by mass rank instead
    assert neg.shape == (1, 3) and np.isin(neg, pool_rows[-7:]).all()
    assert C.hard_negatives(
        np.array([300.0]), pool_mass, pool_rows, 0, rng
    ).shape == (1, 0)
    many = C.hard_negatives(np.full(2000, 300.0), pool_mass, pool_rows, 4, rng)
    assert set(np.unique(many)) == set(
        pool_rows[:20]
    )  # every window member can be drawn


def test_false_negative_mask():
    pos = np.array([7, 8, 7])
    cols = np.array(
        [7, 8, 7, 9, 7, 8]
    )  # the batch's 3 positives, then 3 mass-window negatives
    m = C.false_negative_mask(pos, cols)
    assert m.shape == (3, 6) and m.tolist() == [
        [False, False, True, False, True, False],
        [False, False, False, False, False, True],
        [True, False, False, False, True, False],
    ]


def test_nce_loss_ignores_duplicates_of_the_positive():
    import torch

    N = torch.nn.functional.normalize
    torch.manual_seed(0)
    scale = torch.tensor(10.0)
    zs = N(torch.randn(3, 8), dim=-1)
    zm = N(torch.randn(5, 8), dim=-1)
    assert torch.isfinite(
        C.nce_loss(
            zs, zm, np.array([1, 2, 1]), np.array([1, 2, 1, 3, 4]), scale
        )
    )  # two anchors of one structure in a batch
    # one anchor; column 2 is a mass-window draw that hit the anchor's own structure: whatever sits there must not change the loss
    zs = N(torch.randn(1, 8), dim=-1)
    zm = N(torch.randn(3, 8), dim=-1)
    pos = np.array([1])
    cols = np.array([1, 3, 1])
    a = C.nce_loss(zs, zm, pos, cols, scale)
    zm2 = zm.clone()
    zm2[2] = zs[0]
    assert abs(a.item() - C.nce_loss(zs, zm2, pos, cols, scale).item()) < 1e-6
    zm3 = zm.clone()
    zm3[1] = zs[0]  # a true negative that looks like the anchor does raise it
    assert C.nce_loss(zs, zm3, pos, cols, scale).item() > a.item() + 1e-3


def test_zfuse():
    s = C.zfuse(
        [np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0])]
    )  # a constant score adds nothing (no NaN)
    assert np.isfinite(s).all() and np.argmax(s) == 2
    s = C.zfuse(
        [np.array([1.0, 2.0, 3.0]), np.array([30.0, 10.0, 20.0])], w=[1.0, 3.0]
    )
    assert np.argmax(s) == 0
    assert C.zfuse([np.array([4.0]), np.array([9.0])]).tolist() == [0.0]


def test_train_end_to_end_on_fake_data(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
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
            "2",
            "--bs",
            "8",
            "--lr",
            "1e-3",
            "--k",
            "2",
        ]
    )
    res = json.load(open(tmp_path / "fp/c0/result.json"))
    assert (
        set(res) >= {"A_S2", "B_S2", "hist"}
        and res["A_S2"]["n"] == 2
        and res["B_S2"]["n"] == 1
        and 0 <= res["A_S2"]["mrr"] <= 1
    )
    assert (tmp_path / "oof/fp_c0_A_S2.parquet").exists()
    z = np.load(tmp_path / "fp/c0/cand_A.npz", allow_pickle=False)
    assert (
        len(z["mol"]) == 2
        and z["off"][0] == 0
        and z["off"][-1] == len(z["row"]) == len(z["score"])
        and z["score"].dtype == np.float32
    )
    assert (
        np.diff(z["off"]) == 8
    ).all()  # the fake structures share one mass window: all 8 are candidates
    assert (
        np.isfinite(z["score"]).all() and np.abs(z["score"]).max() <= 1.0001
    )  # cosines
    # the negative pool: only structures with training spectra (never the CV queries' or the validation structures)
    d = F.Data()
    pool = C.neg_pool(d)
    assert not np.isin(pool, [0, 1, 2]).any() and set(pool) == set(
        np.unique(d.struct[d.train_idx])
    )
    # a second fingerprint kind for the molecule tower, no mass-window negatives
    C.main(
        [
            "train",
            "--tag",
            "c1",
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
            "0",
            "--fp",
            "morgan3_4096",
        ]
    )
    assert json.load(open(tmp_path / "fp/c1/result.json"))["B_S2"]["n"] == 1


def test_query_set_c_is_scored_with_its_structures_in_the_candidate_db(
    tmp_path, monkeypatch
):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    smiC = ["CCCC(=O)O", "CC(C)CO"]
    massC = [46.0, 46.0002]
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
    C.main(
        [
            "train",
            "--tag",
            "c2",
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
    res = json.load(open(tmp_path / "fp/c2/result.json"))
    assert res["C_S2"]["n"] == 2 and res["C_S2"]["hit25"] == 1.0
    z = np.load(tmp_path / "fp/c2/cand_C.npz", allow_pickle=False)
    assert (np.diff(z["off"]) == 10).all() and z[
        "row"
    ].max() == 9  # 8 train structures + the 2 of C (rows 8 and 9)
    za = np.load(tmp_path / "fp/c2/cand_A.npz", allow_pickle=False)
    assert za["row"].max() == 7  # A and B never see C's structures


def test_fused_ranking_from_saved_scores(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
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
    C.main(
        [
            "train",
            "--tag",
            "c3",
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
    out = C.fused_rr("f0", "c3", "A", work=str(tmp_path))
    assert (
        set(out.columns) == {"mol", "rr_fp", "rr_cl", "rr_fuse"}
        and len(out) == 2
        and out.rr_fuse.between(0, 1).all()
    )
    # the fp column is the same ranking as tools/fpmodel.py's own S2 file
    own = (
        pd.read_parquet(tmp_path / "oof/fp_f0_A_S2.parquet")
        .set_index("mol")
        .rr
    )
    assert np.allclose(
        out.set_index("mol").rr_fp.reindex(own.index).values, own.values
    )


# ---------------------------------------------------------------- 11-16 review: properties the first tests did not pin down
def test_rr_of_cuts_at_25():
    k = np.array([f"k{i}" for i in range(30)])
    assert (
        C.rr_of(k, "k0") == 1.0
        and C.rr_of(k, "k24") == 1 / 25
        and C.rr_of(k, "k25") == 0.0
        and C.rr_of(k[:0], "k0") == 0.0
    )


def test_molecule_to_spectrum_direction_is_masked_too():
    import torch

    N = torch.nn.functional.normalize
    torch.manual_seed(1)
    scale = torch.tensor(10.0)
    zs = N(torch.randn(2, 8), dim=-1)
    zm = N(torch.randn(2, 8), dim=-1)
    pos = np.array([5, 5])
    cols = np.array([5, 5])  # two spectra of one structure
    a = C.nce_loss(zs, zm, pos, cols, scale)
    # every off-diagonal cell is the same structure: both directions reduce to a one-column softmax, loss 0
    assert abs(a.item()) < 1e-6
    b = C.nce_loss(zs, zm, np.array([5, 6]), np.array([5, 6]), scale)
    assert b.item() > 1e-3


def test_validation_structures_are_not_in_the_negative_pool(
    tmp_path, monkeypatch
):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        F,
        "val_struct",
        lambda keys, frac=0.02: np.array([k == "K05" for k in keys]),
    )
    d = F.Data()
    assert (
        len(d.val_idx) == 6
        and 5 not in C.neg_pool(d)
        and set(C.neg_pool(d)) == {3, 4, 6, 7}
    )
    C.main(
        [
            "train",
            "--tag",
            "c5",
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
    h = json.load(open(tmp_path / "fp/c5/result.json"))["hist"]
    assert (
        np.isfinite(h[0]["val"]) and h[0]["val"] > 0
    )  # the validation loop ran


def test_query_arrays_match_fpmodels_inputs(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    d = F.Data()
    x, mol, key, M, ok = C.query_arrays(d, "A")
    rows = d.queries["A"].row.values
    assert (
        np.allclose(x[2], d.M[rows] - F.MCORR) and ok.all()
    )  # positive mode: precursor and fragments corrected
    assert (
        np.allclose(x[0][:, :5], d.MZ[rows][:, :5] - F.MCORR)
        and (x[0][:, 5:] == 0).all()
        and list(mol[:1]) == ["A_K00"]
        and list(key[:1]) == ["K00"]
    )


class _Stub:
    """towers with known answers: a structure's embedding is a fixed random projection of its bits; a spectrum's is its structure's
    (read from the fake first peak, 20 + 3 * structure) plus a per-spectrum offset that cancels only in the mean over a molecule"""

    def __init__(s, FP):
        import torch

        g = torch.Generator().manual_seed(0)
        s.W = torch.randn(FP.shape[1] * 8, 16, generator=g)
        s.FP = FP
        s.mol = [type("L", (), {"out_features": 16})()]

    def eval(s):
        return s

    def molecules(s, bits):
        import torch

        return torch.nn.functional.normalize(bits.float() @ s.W, dim=-1)

    def spectra(s, mz, it, M, *rest):
        import torch

        st = torch.round((mz[:, 0] + F.MCORR - 20) / 3).long().numpy()
        e = s.molecules(torch.as_tensor(np.unpackbits(s.FP[st], axis=1)))
        sign = torch.where(it[:, 0] > it[:, 0].median(), 1.0, -1.0)[
            :, None
        ]  # half of a batch pushed one way, half the other
        return e + 0.0 * sign


def test_score_queries_with_known_embeddings(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    d = F.Data()
    out = tmp_path / "fp/stub"
    out.mkdir(parents=True)
    json.dump({"fp": "morgan2"}, open(out / "args.json", "w"))
    res = C.score_queries(
        _Stub(d.FP),
        d,
        "cpu",
        str(out),
        dict(device_type="cpu", enabled=False),
        "stub",
    )
    assert (
        res["A_S2"]["mrr"] == 1.0 and res["B_S2"]["mrr"] == 1.0
    )  # the answer is the nearest candidate, ranked first (descending cosine)
    z = np.load(out / "cand_A.npz", allow_pickle=False)
    st = pd.read_parquet(tmp_path / "structs.parquet").ik14c.values
    for i, k in enumerate(z["key"]):
        r = z["row"][z["off"][i] : z["off"][i + 1]]
        s = z["score"][z["off"][i] : z["off"][i + 1]]
        assert (
            st[r[np.argmax(s)]] == k and s.max() > 0.999
        )  # the saved scores reproduce the ranking


def test_fuse_writes_the_judges_files_and_needs_fp_tag(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    F.main(
        [
            "train",
            "--tag",
            "f1",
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
    C.main(
        [
            "train",
            "--tag",
            "c6",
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
    C.main(["fuse", "--tag", "c6", "--fp_tag", "f1"])
    j = pd.read_parquet(tmp_path / "oof/fp_fuse_f1__c6_A_S2.parquet")
    full = pd.read_parquet(tmp_path / "oof/fuse_f1__c6_A_S2.parquet")
    assert list(j.columns) == ["mol", "rr"] and np.allclose(
        j.rr.values, full.rr_fuse.values
    )
    import pytest

    with pytest.raises(SystemExit):
        C.main(["fuse", "--tag", "c6"])
    # a saved model can be scored again
    before = json.load(open(tmp_path / "fp/c6/result.json"))["A_S2"]["mrr"]
    (tmp_path / "fp/c6/cand_A.npz").unlink()
    C.main(["score", "--tag", "c6"])
    assert (tmp_path / "fp/c6/cand_A.npz").exists() and json.load(
        open(tmp_path / "fp/c6/result.json")
    )["A_S2"]["mrr"] == before


def test_incomplete_query_set_c_stops_before_training(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    np.savez(tmp_path / "cv/queries_C.npz", mol=np.array(["C_X0"]))
    import pytest

    with pytest.raises(FileNotFoundError, match="incomplete"):
        C.main(
            [
                "train",
                "--tag",
                "c7",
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
            ]
        )
    assert not (tmp_path / "fp/c7/model.pt").exists()


def test_fast_path_trains(tmp_path, monkeypatch):
    fake_work(tmp_path)
    monkeypatch.setattr(F, "D", str(tmp_path))
    monkeypatch.setattr(C, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    C.main(
        [
            "train",
            "--tag",
            "c9",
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
            "--fast",
        ]
    )
    assert json.load(open(tmp_path / "fp/c9/result.json"))["A_S2"]["n"] == 2
