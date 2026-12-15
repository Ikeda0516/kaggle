"""tools/flare.py (11-18): atom graphs, the GPU graph batch, the FILIP / FLARE score, training and the rerank on fake data."""

import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, cv2 as V, fprank as R, flare as L
from test_fpmodel import fake_work


def test_graph_of_small_molecules():
    x, e = L.graph_of("CCO")
    assert (
        x.shape == (3, 7)
        and len(e) == 4
        and {tuple(r) for r in e} == {(0, 1), (1, 0), (1, 2), (2, 1)}
    )
    assert (
        x[2, 0] == L.ATOMS.index(8) + 1 and x[0, 2] == 3
    )  # O; a methyl has 3 H
    x, e = L.graph_of("c1ccccc1")
    assert x[:, 4].all() and x[:, 5].all() and len(e) == 12
    x, e = L.graph_of("not a smiles")
    assert x.shape == (1, 7) and len(e) == 0
    assert (L.graph_of(None)[0] == 0).all()


def test_gpu_graph_batch_matches_the_molecules():
    import torch

    g = [L.graph_of(s) for s in ("CCO", "C", "c1ccccc1", "CC(=O)O")]
    z = L.pack(g)
    G = L.GpuGraphs(z, "cpu")
    x, E, nm, pos, na = G.batch(torch.tensor([2, 0, 0]))
    assert (
        na.tolist() == [6, 3, 3]
        and len(x) == 12
        and nm.tolist() == [0] * 6 + [1] * 3 + [2] * 3
        and pos.tolist() == list(range(6)) + [0, 1, 2] * 2
    )
    assert len(E) == 12 + 4 + 4 and int(E.min()) >= 0 and int(E.max()) < 12
    assert all(
        int(nm[a]) == int(nm[b]) for a, b in E.tolist()
    )  # no bond crosses molecules
    assert torch.equal(x[6:9], torch.as_tensor(g[0][0].astype(np.int64)))


def test_fine_score_is_one_for_identical_parts_and_ignores_padding():
    import torch

    P = torch.nn.functional.normalize(torch.randn(1, 4, 8), dim=-1)
    pm = torch.tensor([[True, True, True, False]])
    A = torch.zeros(1, 2, 5, 8)
    A[0, 0, :3] = P[0, :3]
    A[0, 0, 3:] = 99.0
    am = torch.zeros(1, 2, 5, dtype=torch.bool)
    am[0, 0, :3] = True
    A[0, 1, :3] = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    am[0, 1, :3] = True
    s = L.fine_score(P, pm, A, am)
    assert (
        torch.allclose(s[0, 0], torch.tensor(1.0), atol=1e-5)
        and s[0, 1] < s[0, 0]
    )


def test_combine_keeps_window_members_first():
    s1 = np.array([3.0, 2.0, 1.0])
    s2 = np.array([0.0, 0.0, 9.0])
    inw = np.array([True, False, True])
    assert L.combine(s1, s2, inw, 0.0).tolist() == [0, 2, 1] and L.combine(
        s1, s2, inw, float("inf")
    ).tolist() == [2, 0, 1]


def test_train_and_rerank_end_to_end(tmp_path, monkeypatch):
    fake_work(tmp_path)
    for mod in (F, V, R, L):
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
    L.main(["graphs", "--nproc", "1"])
    gz = np.load(tmp_path / "graphs.npz")
    assert (gz["key"] == V.load_db(str(tmp_path))["key"]).all() and len(
        gz["ptr"]
    ) == len(gz["key"]) + 1
    L.main(
        [
            "train",
            "--tag",
            "fl0",
            "--d",
            "32",
            "--slayers",
            "1",
            "--mlayers",
            "2",
            "--heads",
            "4",
            "--k",
            "4",
            "--bs",
            "8",
            "--epochs",
            "2",
        ]
    )
    r = json.load(open(tmp_path / "fp/fl0/result.json"))
    assert len(r["hist"]) == 2 and np.isfinite(r["hist"][-1]["train"])
    # a first stage: fprank's predictions, then the rerank over its top candidates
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
    L.main(["rerank", "--tag", "fl0", "--first", "fr0", "--top", "64"])
    df = pd.read_parquet(tmp_path / "oof/flare_fl0__fr0_A.parquet")
    assert len(df) == 2 and df.filter(like="rr_").to_numpy().max() <= 1
    first = (
        V.eval_tag("fr0", "A", V.load_db(str(tmp_path)), window=(0.0, 2.0))
        .set_index("mol")
        .rr_narrow
    )
    assert np.allclose(
        df.set_index("mol")["rr_0.0"].reindex(first.index).values, first.values
    )  # lam 0 = the first stage exactly


def test_product_rr_orders_by_the_combined_score():
    """11-18 H-GEN3b: the derivatives of one molecule -> rr per lambda (window members first, as combine)"""
    s1 = np.array([3.0, 2.0, 1.0])
    s2 = np.array([0.0, 0.0, 9.0])
    ppm = np.array([0.0, 0.0, 0.0])
    isans = np.array([False, False, True])
    assert L.product_rr(
        s1, s2, ppm, isans, (0.0, 2.0), [0.0, float("inf")]
    ) == [1 / 3, 1.0]
    assert L.product_rr(
        np.zeros(0),
        np.zeros(0),
        np.zeros(0),
        np.zeros(0, bool),
        (0.0, 2.0),
        [0.0],
    ) == [0.0]


def test_genrank_end_to_end(tmp_path, monkeypatch):
    test_train_and_rerank_end_to_end(tmp_path, monkeypatch)
    z = np.load(tmp_path / "fp/fr0/pred_A.npz")
    mols = [str(m) for m in z["mol"]]
    smi = ["CCO", "CCCO", "CC(C)O", "CCN"]
    off = np.array([0, 3, 4][: len(mols) + 1])
    for name in ("A", "B"):
        zz = np.load(tmp_path / f"fp/fr0/pred_{name}.npz")
        ms = [str(m) for m in zz["mol"]]
        n = [3, 1] + [0] * (len(ms) - 2)
        off = np.concatenate([[0], np.cumsum(n)])
        k = int(off[-1])
        np.savez(
            tmp_path / f"fp/fr0/gen1_{name}_S3.npz",
            mol=np.array(ms, dtype=str),
            off=off,
            score=np.array([3.0, 2.0, 1.0, 0.5][:k]),
            ppm=np.zeros(k),
            isans=np.array([False, False, True, True][:k]),
            smiles=np.array(smi[:k], dtype=str),
        )
    L.main(["genrank", "--tag", "fl0", "--first", "fr0", "--mode", "S3"])
    df = pd.read_parquet(
        tmp_path / "oof/flaregen_fl0__fr0_A_S3.parquet"
    ).set_index("mol")
    assert (
        len(df) == len(mols)
        and df.loc[mols[0], "rr_0.0"] == 1 / 3
        and df.loc[mols[1], "rr_0.0"] == 1.0
    )
    assert (df.filter(like="rr_").to_numpy() <= 1).all()
    s2 = np.load(tmp_path / "fp/fr0/flare_fl0_A_S3.npy")
    assert (
        len(s2) == len(np.load(tmp_path / "fp/fr0/gen1_A_S3.npz")["score"])
        and np.isfinite(s2).all()
    )


def test_chainrank_end_to_end(tmp_path, monkeypatch):
    """11-18 H-CHAIN-FLARE: FLARE re-orders a whole pipeline's 25 guesses per molecule (a submission.csv of the chain CV)"""
    test_train_and_rerank_end_to_end(tmp_path, monkeypatch)
    import metric as M

    st = pd.read_parquet(tmp_path / "structs.parquet")
    qa = pd.read_parquet(tmp_path / "cv/queries_A.parquet")
    keys = list(dict.fromkeys(qa.ik14c.astype(str)))[:2]
    smi = dict(zip(st.ik14c.astype(str), st.smiles))
    ans = pd.DataFrame(
        {
            "molecule_id": ["m_1", "m_2", "m_3"],
            "set": ["A1", "A2", "C3"],
            "ik14c": keys + ["ZZ"],
            "smiles": [smi[keys[0]], smi[keys[1]], "CCCCCCCCCC"],
        }
    )
    ans.to_parquet(tmp_path / "ans.parquet")
    other = [
        s for s in st.smiles if M.ik14(s) not in {M.ik14(smi[k]) for k in keys}
    ][:2]
    with open(tmp_path / "sub.csv", "w") as f:
        f.write("molecule_id,smiles\n")
        f.write(
            f"m_1,{other[0]};{smi[keys[0]]};{other[1]}\nm_2,{smi[keys[1]]};{other[0]}\nm_3,{other[0]}\n"
        )
    L.main(
        [
            "chainrank",
            "--tag",
            "fl0",
            "--sub",
            str(tmp_path / "sub.csv"),
            "--answers",
            str(tmp_path / "ans.parquet"),
            "--out",
            "chain_x",
        ]
    )
    df = pd.read_parquet(
        tmp_path / "oof/flarechain_fl0_chain_x.parquet"
    ).set_index("molecule_id")
    assert (
        df.loc["m_1", "rr_0.0"] == 0.5
        and df.loc["m_2", "rr_0.0"] == 1.0
        and df.loc["m_3", "rr_0.0"] == 0.0
    )
    c = pd.read_parquet(tmp_path / "oof/flarechain_cand_fl0_chain_x.parquet")
    assert {"molecule_id", "pos", "s2", "isans"} <= set(
        c.columns
    ) and c.isans.sum() == 2
    assert (
        set(df["set"]) == {"A1", "A2", "C3"}
        and (df.filter(like="rr_").to_numpy() <= 1).all()
        and df.loc["m_3"].filter(like="rr_").max() == 0
    )


def test_train_all_uses_the_held_out_structures(tmp_path, monkeypatch):
    """11-18 H-DEPLOY-FLARE: --all trains on the A/B structures too (the model for the submission; its CV numbers are leaky)"""
    test_train_and_rerank_end_to_end(tmp_path, monkeypatch)
    L.main(
        [
            "train",
            "--tag",
            "flall",
            "--d",
            "32",
            "--slayers",
            "1",
            "--mlayers",
            "1",
            "--heads",
            "4",
            "--k",
            "4",
            "--bs",
            "8",
            "--epochs",
            "1",
            "--all",
        ]
    )
    r = json.load(open(tmp_path / "fp/flall/result.json"))
    assert r["args"]["all"] is True and np.isfinite(r["hist"][-1]["train"])
    assert len(F.Data(work=str(tmp_path), all_structs=True).train_idx) > len(
        F.Data(work=str(tmp_path)).train_idx
    )


def test_genrank_tta_writes_its_own_outputs(tmp_path, monkeypatch):
    """11-19 H-TTA: --tta K averages over K augmented copies; the outputs carry _ttaK"""
    test_genrank_end_to_end(tmp_path, monkeypatch)
    L.main(
        [
            "genrank",
            "--tag",
            "fl0",
            "--first",
            "fr0",
            "--mode",
            "S3",
            "--tta",
            "2",
        ]
    )
    a = pd.read_parquet(tmp_path / "oof/flaregen_fl0_tta2__fr0_A_S3.parquet")
    b = pd.read_parquet(tmp_path / "oof/flaregen_fl0__fr0_A_S3.parquet")
    assert (
        len(a) == len(b)
        and (a["rr_0.0"].values == b["rr_0.0"].values).all()
        and np.isfinite(
            np.load(tmp_path / "fp/fr0/flare_fl0_tta2_A_S3.npy")
        ).all()
    )


# ---------------------------------------------------------------- 11-24 H-PC3D: the molecule as a point cloud of its atoms
def test_coords_of_aligns_with_the_graph_and_is_centred():
    for s in ("CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1"):
        x, _ = L.graph_of(s)
        xyz, ok = L.coords_of(s)
        assert (
            xyz.shape == (len(x), 3)
            and ok
            and np.abs(xyz.astype(np.float32).mean(0)).max() < 0.05
        )
    d = np.linalg.norm(
        L.coords_of("CC")[0][0].astype(np.float32)
        - L.coords_of("CC")[0][1].astype(np.float32)
    )
    assert 1.4 < d < 1.65  # C-C bond
    xyz, ok = L.coords_of("not a smiles")
    assert xyz.shape == (1, 3) and not ok


def test_pack_carries_coordinates_and_the_batch_returns_them():
    import torch

    g = [L.mol3d_of(s) for s in ("CCO", "C", "c1ccccc1")]
    z = L.pack(g)
    assert z["xyz"].shape == (10, 3)
    G = L.GpuGraphs(z, "cpu")
    b = G.batch(torch.tensor([2, 0]))
    assert (
        len(b) == 6
        and b[5].shape == (9, 3)
        and torch.allclose(b[5][:6], torch.as_tensor(z["xyz"][4:10]).float())
    )
    assert (
        len(
            L.GpuGraphs(L.pack([L.graph_of("CCO")]), "cpu").batch(
                torch.tensor([0])
            )
        )
        == 5
    )  # plain graphs: as before


def test_point_cloud_encoder_is_rotation_invariant_and_ignores_bonds():
    import torch

    torch.manual_seed(0)
    model = L.make_model(32, 1, 2, 4, mol="pc").eval()
    z = L.pack([L.mol3d_of("CC(=O)Nc1ccc(O)cc1"), L.mol3d_of("CCO")])
    G = L.GpuGraphs(z, "cpu")
    x, E, nm, pos, na, xyz = G.batch(torch.tensor([0, 1]))
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    with torch.no_grad():
        a, am = model.mol(x, E, nm, pos, na, xyz)
        b, _ = model.mol(x, E, nm, pos, na, xyz @ q.T + 5.0)
        c, _ = model.mol(x, E[:0], nm, pos, na, xyz)
        d, _ = model.mol(x, E, nm, pos, na, xyz * 2)
    assert (
        torch.allclose(a[am], b[am], atol=1e-4)
        and torch.allclose(a[am], c[am], atol=1e-6)
        and not torch.allclose(a[am], d[am], atol=1e-3)
    )
    assert torch.allclose(
        a[am].norm(dim=-1), torch.ones(int(am.sum())), atol=1e-4
    )


def test_train_and_rerank_point_cloud_end_to_end(tmp_path, monkeypatch):
    test_train_and_rerank_end_to_end(tmp_path, monkeypatch)
    L.main(["coords", "--nproc", "1"])
    cz = np.load(tmp_path / "coords.npz")
    gz = np.load(tmp_path / "graphs.npz")
    assert (cz["ptr"] == gz["ptr"]).all() and len(cz["xyz"]) == len(gz["x"])
    L.main(
        [
            "train",
            "--tag",
            "pc0",
            "--mol",
            "pc",
            "--d",
            "32",
            "--slayers",
            "1",
            "--mlayers",
            "2",
            "--heads",
            "4",
            "--k",
            "4",
            "--bs",
            "8",
            "--epochs",
            "1",
        ]
    )
    r = json.load(open(tmp_path / "fp/pc0/result.json"))
    assert r["args"]["mol"] == "pc" and np.isfinite(r["hist"][-1]["train"])
    L.main(["rerank", "--tag", "pc0", "--first", "fr0", "--top", "64"])
    df = pd.read_parquet(tmp_path / "oof/flare_pc0__fr0_A.parquet")
    a = pd.read_parquet(tmp_path / "oof/flare_fl0__fr0_A.parquet")
    assert (df["rr_0.0"].values == a["rr_0.0"].values).all() and (
        df.filter(like="rr_").to_numpy() <= 1
    ).all()


def test_point_cloud_element_only_ignores_graph_features():
    """11-24 H-PC3D-E: --pc_elem uses only the element of each point (no degree / H / aromatic / ring / hybridization)"""
    import torch

    torch.manual_seed(0)
    model = L.make_model(32, 1, 2, 4, mol="pc", pc_elem=True).eval()
    z = L.pack([L.mol3d_of("c1ccccc1O")])
    G = L.GpuGraphs(z, "cpu")
    x, E, nm, pos, na, xyz = G.batch(torch.tensor([0]))
    x2 = x.clone()
    x2[:, 1:] = 0
    with torch.no_grad():
        a, am = model.mol(x, E, nm, pos, na, xyz)
        b, _ = model.mol(x2, E, nm, pos, na, xyz)
    assert torch.allclose(a[am], b[am], atol=1e-6)


def test_point_cloud_caps_the_atoms_of_huge_molecules():
    """11-25 H-PC3D (OOM at 47 GB): atoms beyond pc_max_atoms are left out of the point cloud; training still back-propagates"""
    import torch

    torch.manual_seed(0)
    model = L.make_model(32, 1, 2, 4, mol="pc", pc_max_atoms=8)
    z = L.pack([L.mol3d_of("C" * 12), L.mol3d_of("CCO")])
    G = L.GpuGraphs(z, "cpu")
    b = G.batch(torch.tensor([0, 1]))
    a, am = model.mol(*b)
    assert a.shape[1] == 8 and am.sum(1).tolist() == [8, 3]
    a[am].sum().backward()
    assert all(p.grad is not None for p in model.mol.qkv.parameters())


# ---------------------------------------------------------------- 11-25 H-PC3D-2: the graph model + a gated 3D residual, warm-started
def test_hybrid_equals_the_graph_model_at_init_and_is_rotation_invariant():
    """gates start at 0 (ReZero): before any training the hybrid IS the graph model it was initialised from"""
    import torch

    torch.manual_seed(0)
    g = L.make_model(32, 1, 2, 4, mol="graph").eval()
    h = L.make_model(32, 1, 2, 4, mol="hyb").eval()
    miss = h.load_state_dict(g.state_dict(), strict=False)
    assert not miss.unexpected_keys and all(
        ".mol." in "." + k or k.startswith("mol.") for k in miss.missing_keys
    )
    z = L.pack([L.mol3d_of("CC(=O)Nc1ccc(O)cc1"), L.mol3d_of("CCO")])
    G = L.GpuGraphs(z, "cpu")
    x, E, nm, pos, na, xyz = G.batch(torch.tensor([0, 1]))
    with torch.no_grad():
        a, am = g.mol(x, E, nm, pos, na)
        b, bm = h.mol(x, E, nm, pos, na, xyz)
    assert torch.equal(am, bm) and torch.allclose(a[am], b[bm], atol=1e-6)
    with torch.no_grad():
        for p in h.mol.gate:
            p.fill_(0.5)
        c, _ = h.mol(x, E, nm, pos, na, xyz)
        q, _ = torch.linalg.qr(torch.randn(3, 3))
        d, _ = h.mol(x, E, nm, pos, na, xyz @ q.T - 3.0)
        e, _ = h.mol(x, E, nm, pos, na, xyz * 1.7)
    assert (
        not torch.allclose(a[am], c[am], atol=1e-3)
        and torch.allclose(c[am], d[am], atol=1e-5)
        and (c[am] - e[am]).abs().max() > 1e-4
    )


def test_hybrid_drop3d_and_noise_only_in_training():
    import torch

    torch.manual_seed(0)
    h = L.make_model(32, 1, 2, 4, mol="hyb", drop3d=1.0, xyz_noise=0.5)
    with torch.no_grad():
        for p in h.mol.gate:
            p.fill_(0.5)
    g = L.make_model(32, 1, 2, 4, mol="graph")
    g.load_state_dict(
        {k: v for k, v in h.state_dict().items() if k in g.state_dict()}
    )
    z = L.pack([L.mol3d_of("c1ccccc1O")])
    b = L.GpuGraphs(z, "cpu").batch(torch.tensor([0]))
    h.train()
    g.train()
    torch.manual_seed(1)
    a, am = h.mol(*b)
    torch.manual_seed(1)
    r, _ = g.mol(*b[:5])
    assert torch.allclose(
        a[am], r[am], atol=1e-6
    )  # drop3d = 1: the 3D branch is off in training
    h.eval()
    c1, _ = h.mol(*b)
    c2, _ = h.mol(*b)
    assert torch.equal(c1, c2) and not torch.allclose(c1[am], a[am], atol=1e-3)


def test_train_hybrid_warm_started_from_a_graph_tag(tmp_path, monkeypatch):
    test_train_and_rerank_end_to_end(tmp_path, monkeypatch)
    L.main(["coords", "--nproc", "1"])
    L.main(
        [
            "train",
            "--tag",
            "hy0",
            "--mol",
            "hyb",
            "--init",
            "fl0",
            "--d",
            "32",
            "--slayers",
            "1",
            "--mlayers",
            "2",
            "--heads",
            "4",
            "--k",
            "4",
            "--bs",
            "8",
            "--epochs",
            "1",
        ]
    )
    r = json.load(open(tmp_path / "fp/hy0/result.json"))
    assert (
        r["args"]["mol"] == "hyb"
        and r["args"]["init"] == "fl0"
        and np.isfinite(r["hist"][-1]["train"])
    )
    L.main(["rerank", "--tag", "hy0", "--first", "fr0", "--top", "64"])
    df = pd.read_parquet(tmp_path / "oof/flare_hy0__fr0_A.parquet")
    assert (df.filter(like="rr_").to_numpy() <= 1).all()
    with pytest.raises(AssertionError):
        L.main(
            [
                "train",
                "--tag",
                "hy1",
                "--mol",
                "hyb",
                "--init",
                "fl0",
                "--d",
                "64",
                "--slayers",
                "1",
                "--mlayers",
                "2",
                "--heads",
                "4",
                "--k",
                "4",
                "--bs",
                "8",
                "--epochs",
                "1",
            ]
        )
