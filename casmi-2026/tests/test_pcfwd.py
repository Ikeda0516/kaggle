"""Tests of tools/pcfwd.py (12-09 H-PCLOUD: a point-cloud forward model, Point Transformer on the atoms of a candidate)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pcfwd as P  # noqa: E402

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
GLUCOSE = "OCC1OC(O)C(O)C(O)C1O"


def test_constants_match_the_fingerprint_model():
    import fpmodel

    assert P.ADDUCT_LIST == fpmodel.ADDUCT_LIST
    assert list(P.instr_family(["timsTOF", "Q-TOF", "Orbitrap", None])) == [0, 1, 2, 3]
    assert P.NB * P.BIN == pytest.approx(1250.0)
    import libsearch

    assert P.ADDUCT_SHIFT == pytest.approx([libsearch.ADDUCTS[a][0] for a in P.ADDUCT_LIST])
    assert all(libsearch.ADDUCTS[a][1] == 1 for a in P.ADDUCT_LIST)
    assert np.isnan(P.neutral_mass([100.0], [-1])[0]) and P.neutral_mass([181.05], [0])[0] == pytest.approx(181.05 - 1.007276)


def test_cloud_shapes_features_and_geometry():
    feats, xyz, bonds, is3d = P.cloud(ASPIRIN)
    assert feats.shape == (13, 7) and xyz.shape == (13, 3) and bonds.shape == (13, 2)
    assert is3d
    assert np.allclose(xyz.mean(0), 0, atol=1e-4)
    d = np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1)
    assert (d > 1.0).all() and (d < 1.7).all()
    for i, k in enumerate(P.NFEAT):
        assert feats[:, i].min() >= 0 and feats[:, i].max() < k
    assert P.ELEMENTS[feats[0, 0]] == "C" and feats[0, 3] == 3  # the methyl carbon has 3 H


def test_cloud_is_deterministic_and_refuses_bad_input():
    a, b = P.cloud(GLUCOSE), P.cloud(GLUCOSE)
    assert np.array_equal(a[1], b[1])
    assert P.cloud("not a smiles") is None
    assert P.cloud("") is None
    assert P.cloud("C" * (P.N_MAX + 1)) is None


def test_bin_vec_sums_within_a_bin_and_drops_the_rest():
    v = P.bin_vec(np.array([100.01, 100.05, 200.0, 2000.0]), np.array([0.6, 0.8, 0.0, 1.0]))
    assert v.shape == (P.NB,)
    assert v[int(100.01 / P.BIN)] == pytest.approx(1.0)
    assert np.count_nonzero(v) == 1


def test_save_and_load_clouds_round_trip(tmp_path):
    res = [P.cloud(ASPIRIN), None, P.cloud(GLUCOSE)]
    path = tmp_path / "c.npz"
    P.save_clouds(path, res)
    C = P.load_clouds(path)
    assert list(C["ok"]) == [True, False, True]
    assert list(np.diff(C["offs"])) == [13, 0, 12]
    f, x, b = P.cloud_of(C, 2)
    assert np.array_equal(f, res[2][0]) and np.allclose(x, res[2][1], atol=1e-2) and np.array_equal(b, res[2][2])


torch = pytest.importorskip("torch")


def cond(n, prec=181.05, adduct=0):
    return dict(adduct=torch.full((n,), adduct, dtype=torch.long), mode=torch.zeros(n, dtype=torch.long),
                instr=torch.zeros(n, dtype=torch.long), ce=torch.full((n,), float("nan")),
                nm=torch.full((n,), prec - 1.007276), pbin=torch.full((n,), int(prec / P.BIN), dtype=torch.long))


def model_of(arm="radius", seed=0):
    torch.manual_seed(seed)
    return P.build_model(d=32, layers=2, groups=4, arm=arm, r=3.0, hidden=64).eval()


def run(m, clouds, **kw):
    feats, xyz, adj, amask = (torch.as_tensor(a) for a in P.pad(clouds))
    with torch.no_grad():
        return m(feats, xyz, adj, amask, **cond(len(clouds), **kw))


def test_output_shape_is_non_negative_and_cut_above_the_precursor():
    out = run(model_of(), [P.cloud(ASPIRIN), P.cloud(GLUCOSE)])
    assert out.shape == (2, P.NB)
    assert (out >= 0).all()
    assert (out[:, int(181.05 / P.BIN) + 6:] == 0).all()
    assert out.sum() > 0


def test_padding_and_atom_order_do_not_matter():
    m = model_of()
    a = P.cloud(ASPIRIN)
    alone = run(m, [a])[0]
    padded = run(m, [a, P.cloud("CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC")])[0]
    assert torch.allclose(alone, padded, atol=1e-5)
    perm = np.random.default_rng(1).permutation(len(a[0]))
    inv = np.argsort(perm)
    shuffled = (a[0][perm], a[1][perm], inv[a[2]].astype(a[2].dtype))
    assert torch.allclose(alone, run(m, [shuffled])[0], atol=1e-5)


def test_rotation_does_not_matter():
    m = model_of()
    f, x, b, _ = P.cloud(ASPIRIN)
    q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))
    assert torch.allclose(run(m, [(f, x, b)])[0], run(m, [(f, (x @ q.T).astype(np.float32), b)])[0], atol=1e-4)


def test_the_three_arms_differ_only_in_who_attends():
    f, x, b, _ = P.cloud(ASPIRIN)
    feats, xyz, adj, amask = (torch.as_tensor(a) for a in P.pad([(f, x, b)]))
    dist = torch.cdist(xyz, xyz)[0]
    for arm in ("radius", "full", "bond"):
        _, mask = model_of(arm).geometry(xyz, adj, amask)
        mask = mask[0]
        assert mask.diagonal().all()
        if arm == "radius":
            assert torch.equal(mask, dist <= 3.0)
        elif arm == "full":
            assert mask.all()
        else:
            a1 = adj[0] | torch.eye(len(f), dtype=torch.bool)
            assert torch.equal(mask, (a1.float() @ a1.float()) > 0)
    m = model_of("radius")
    rel, _ = m.geometry(xyz, adj, amask)
    assert rel.shape == (1, len(f), len(f), P.NRBF + P.HOPS)


def test_reverse_head_moves_with_the_precursor():
    m = model_of()
    with torch.no_grad():
        m.fwd.weight.zero_(), m.fwd.bias.zero_(), m.rev.weight.zero_(), m.gate.weight.zero_()
        m.rev.bias.fill_(-5.0)
        m.rev.bias[90] = 5.0  # a neutral loss of 18 Da
        m.gate.bias.fill_(-30.0)  # all reverse
    for prec in (181.05, 300.0):
        out = run(m, [P.cloud(ASPIRIN)], prec=prec)[0]
        assert int(out.argmax()) == int(prec / P.BIN) - 90


def test_cos_loss_and_target():
    mz = torch.tensor([[100.01, 150.0, 0.0]])
    it = torch.tensor([[0.6, 0.8, 0.0]])
    t = P.target_dense(mz, it)
    assert t.shape == (1, P.NB) and torch.allclose(t.norm(dim=1), torch.ones(1))
    assert P.cos_loss(3 * t, t).item() == pytest.approx(0.0, abs=1e-6)
    assert P.cos_loss(torch.zeros_like(t), t).item() == pytest.approx(1.0)


def test_make_batches_respects_the_budget_and_covers_every_row():
    rng = np.random.default_rng(0)
    idx = np.arange(1000)
    natoms = rng.integers(5, 90, size=1000)
    bs = P.make_batches(idx, natoms, bs=64, budget=64 * 30 * 30, rng=rng)
    assert sorted(np.concatenate(bs).tolist()) == idx.tolist()
    for b in bs:
        assert len(b) <= 64 and (len(b) * natoms[b].max() ** 2 <= 64 * 30 * 30 or len(b) <= P.MIN_BATCH)


def test_predict_cos_matches_a_direct_computation():
    m = model_of()
    clouds = [P.cloud(ASPIRIN), P.cloud(GLUCOSE)]
    q = [(np.array([43.0, 121.03, 163.04], np.float32), np.array([0.5, 0.7, 0.5], np.float32), 181.05, 0, 0, 0, np.nan)] * 2
    got = P.predict_cos(m, clouds, q, dev="cpu", bs=1)
    out = run(m, clouds)
    t = np.stack([P.bin_vec(qq[0], qq[1]) for qq in q])
    want = (out.numpy() * t).sum(1) / np.linalg.norm(out.numpy(), axis=1)
    assert np.allclose(got, want, atol=1e-4)


def test_hop_matrix_counts_bonds_and_caps():
    # butane C-C-C-C plus a lone atom (a salt-like fragment)
    H = P.hop_matrix(5, np.array([[0, 1], [1, 2], [2, 3]]), maxhop=2)
    assert H[0, 1] == 1 and H[0, 2] == 2 and H[0, 3] == 3 and H[0, 4] == 3 and H[4, 4] == 0
    assert (H == H.T).all()


def test_rstats_reads_bond_pairs_by_radius():
    res = [P.cloud("CCCCCCCC"), P.cloud("c1ccccc1O")]
    C = {k: v for k, v in zip(("feats", "xyz", "bonds", "offs", "boffs", "ok", "is3d"), (None,) * 7)}
    import tempfile, os

    with tempfile.TemporaryDirectory() as d:
        P.save_clouds(os.path.join(d, "c.npz"), res)
        C = P.load_clouds(os.path.join(d, "c.npz"))
    st = P.rstats(C, [1.7, 2.7, 4.2, 100.0], n_sample=10)
    assert st[1.7]["bond_pairs"]["1"] == pytest.approx(1.0) and st[1.7]["bond_pairs"]["2"] == 0.0
    assert st[2.7]["bond_pairs"]["2"] == pytest.approx(1.0)
    assert st[4.2]["bond_pairs"]["3"] == pytest.approx(1.0)
    assert st[100.0]["share_of_molecule"] == pytest.approx(1.0)
    assert st[1.7]["neighbours"] < st[2.7]["neighbours"] < st[4.2]["neighbours"]
    assert st["structures"] == 2


def test_pick_r_takes_the_smallest_within_tol_and_keeps_a_finite_radius():
    import math

    assert P.pick_r({2.0: 0.50, 3.0: 0.531, 4.0: 0.532, math.inf: 0.525}) == (3.0, 3.0)
    assert P.pick_r({2.0: 0.50, 3.0: 0.52, math.inf: 0.53}) == (math.inf, 3.0)


def test_pick_command_reads_the_pilots(tmp_path):
    import json, math

    for tag, arm, r, v in (("a", "radius", 2.0, 0.40), ("b", "radius", 4.0, 0.45), ("c", "full", 3.0, 0.449)):
        (tmp_path / tag).mkdir()
        (tmp_path / tag / "args.json").write_text(json.dumps(dict(arm=arm, r=r)))
        (tmp_path / tag / "result.json").write_text(json.dumps(dict(hist=[dict(val_cos=0.1), dict(val_cos=v)])))
    P.main(["pick", "--tags", "a,b,c,missing", "--out", str(tmp_path / "o.json"), "--root", str(tmp_path)])
    o = json.loads((tmp_path / "o.json").read_text())
    assert o["r_final"] == 4.0 and o["r_star"] == "4.0" and set(o["table"]) == {"2.0", "4.0", "inf"}
    assert math.isinf(float("inf"))


# ---------------------------------------------------------------- 12-09 H-PCISO (isomer loss and test)
def test_decoys_share_the_formula_skip_self_and_stay_in_the_pool():
    fid = np.array([0, 0, 0, 1, 1, 2, 0, 0])
    pool = np.array([1, 1, 1, 1, 0, 1, 0, 1], bool)  # 4 and 6 are out (val or excluded)
    g = P.iso_groups(fid, pool)
    rows, dec = P.sample_decoys(np.array([0, 3, 5, 6]), fid, g, 2, np.random.default_rng(0))
    for r, d in zip(rows, dec):
        s = [0, 3, 5, 6][r]
        assert fid[d] == fid[s] and d != s and pool[d]
    assert np.bincount(rows, minlength=4).tolist() == [2, 0, 0, 2]  # 3 has no pool isomer, 5 is alone
    r2, d2 = P.sample_decoys(np.array([0, 3, 5, 6]), fid, g, 2, np.random.default_rng(0))
    assert r2.tolist() == rows.tolist() and d2.tolist() == dec.tolist()
    r3, d3 = P.sample_decoys(np.array([0]), fid, g, 10, np.random.default_rng(0))
    assert sorted(d3.tolist()) == [1, 2, 7]  # fewer than k: all of them
    e = P.sample_decoys(np.array([5]), fid, g, 3, np.random.default_rng(0))
    assert e[0].dtype == np.int64 and len(e[0]) == 0


def test_iso_loss_values_and_rows_without_decoys():
    import torch

    c_true = torch.tensor([0.5, 0.9, 0.2], requires_grad=True)
    c_dec = torch.tensor([0.5, 0.5, 0.1, 0.1])
    d_row = torch.tensor([0, 0, 1, 1])
    li = P.iso_loss(c_true, c_dec, d_row, 0.1)
    a = np.log(3.0)  # row 0: three equal cosines
    b = np.log(1 + 2 * np.exp(-8.0))  # row 1: the true one far above
    assert float(li) == pytest.approx((a + b) / 2, rel=1e-5)  # row 2 has no decoys and is left out
    li.backward()
    assert c_true.grad[2] == 0 and c_true.grad[0] < 0  # raising the true cosine lowers the loss
    z = P.iso_loss(c_true, torch.zeros(0), torch.zeros(0, dtype=torch.long), 0.1)
    assert float(z) == 0.0 and z.requires_grad


def test_iso_ranks_and_sample():
    assert P.iso_ranks(np.array([0.5, 0.4, 0.6, 0.9, 0.9, 0.1]), [3, 2, 1]).tolist() == [2, 1, 1]  # a tie counts for the true one
    fid = np.array([0, 0, 0, 1, 2, 2])
    struct = np.array([0, 0, 1, 3, 4, 2, 5])  # spectrum -> structure
    g = P.iso_groups(fid, np.array([1, 1, 1, 1, 0, 1], bool))
    rows, cands = P.iso_sample(np.arange(7), struct, fid, g, 10, 5)
    assert len(set(struct[rows].tolist())) == len(rows)  # one spectrum per structure
    for i, c in zip(rows, cands):
        assert c[0] == struct[i] and all(fid[x] == fid[c[0]] for x in c) and len(set(c.tolist())) == len(c)
    assert 3 not in struct[rows].tolist()  # no isomer in the pool
    assert sorted(struct[rows].tolist()) == [0, 1, 2, 4]
    r1, c1 = P.iso_sample(np.arange(7), struct, fid, g, 2, 1)
    assert len(r1) == 2 and all(len(c) == 2 for c in c1)


def test_iso_eval_runs_on_a_tiny_model():
    import torch

    torch.manual_seed(0)
    smis = ["CCO", "COC", "CC(=O)O", "OCC=O", "c1ccccc1O"]
    res = [P.cloud(s) for s in smis]
    C = dict(feats=np.concatenate([r[0] for r in res]), xyz=np.concatenate([r[1] for r in res]).astype(np.float16),
             bonds=np.concatenate([r[2] for r in res]), offs=np.r_[0, np.cumsum([len(r[0]) for r in res])],
             boffs=np.r_[0, np.cumsum([len(r[2]) for r in res])])
    model = P.build_model(d=32, layers=1, groups=4, arm="full", hidden=64).eval()
    q = lambda i: (np.array([29.0, 45.0]), np.array([1.0, 0.5]), 47.05, 0, 1, 0, 20.0)  # noqa: E731
    out = P.iso_eval(model, C, np.array([0, 2]), [np.array([0, 1]), np.array([2, 3])], q, dev="cpu", bs=4)
    assert out["n"] == 2 and 0 <= out["top1"] <= 1 and 0.5 <= out["mrr"] <= 1 and out["cands"] == 2
    assert P.iso_eval(model, C, np.array([], np.int64), [], q, dev="cpu")["n"] == 0
