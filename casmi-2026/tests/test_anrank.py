import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import anrank as A  # noqa: E402

torch = pytest.importorskip("torch")


def test_clean_drops_the_precursor_and_keeps_the_strongest():
    mz, it = np.array([[50.0, 99.8, 60.0, 0.0]], np.float32), np.array([[0.1, 0.9, 0.3, 0.0]], np.float32)
    m, w = A.clean(mz, it, np.array([100.0]), 2)
    assert m.tolist() == [[60.0, 50.0]] and np.linalg.norm(w) == pytest.approx(1, abs=1e-6) and w[0, 0] > w[0, 1]


def test_finder_sees_direct_and_shifted_peaks():
    q = np.array([[60.0, 80, 100, 120, 140, 160, 0]], np.float32)
    w = (q > 0) / np.sqrt(6)
    lib = np.concatenate([q, np.where(q > 90, q + 14.0157, q), q + 3.3 * (q > 0)]).astype(np.float32)
    lw = np.repeat(w, 3, 0).astype(np.float32)
    pm = np.array([200.0, 214.0157, 207.0])
    S = A.Finder(lib, lw, pm, np.array([True, True, True]), "cpu", top=400.0)
    i, v = S.top(q[0], w[0].astype(np.float32), 200.0, True, torch.zeros(3, dtype=torch.bool))
    assert sorted(i.tolist()) == [0, 1] and np.allclose(v, 1, atol=1e-4)
    i, _ = S.top(q[0], w[0].astype(np.float32), 200.0, True, torch.tensor([True, False, False]))
    assert i.tolist() == [1]
    assert len(S.top(q[0], w[0].astype(np.float32), 200.0, False, torch.zeros(3, dtype=torch.bool))[0]) == 0


def test_distinct_and_cap_rows():
    assert A.distinct([4, 5, 6], [0.9, 0.8, 0.7], {4: 1, 5: 1, 6: 2}) == [(4, 0.9), (6, 0.7)]
    sid, mode = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 0, 1, 0, 0, 0])
    r = A.cap_rows(sid, mode, np.array([1, 1, 1, 1, 1, 0], bool), 1, np.random.default_rng(0))
    assert len(r) == 3 and sorted(zip(sid[r].tolist(), mode[r].tolist())) == [(0, 0), (0, 1), (1, 0)]


def test_matches_marks_same_and_moved_peaks():
    mz = torch.tensor([[50.0, 70.0, 0.0]])
    it = torch.tensor([[0.6, 0.8, 0.0]])
    m = A.matches(mz, it, torch.tensor([100.0]), torch.tensor([[50.01, 84.0157]]), torch.tensor([[0.3, 0.7]]), torch.tensor([114.0157]))
    assert torch.allclose(m, torch.tensor([[[0.3, 0.0], [0.0, 0.7], [0.0, 0.0]]]), atol=1e-6)


def graphs(smiles):
    import flare as L

    return L.GpuGraphs(L.pack([L.graph_of(s) for s in smiles]), "cpu")


def spec(seed, n=2):
    g = torch.Generator().manual_seed(seed)
    mz = torch.rand(n, 5, generator=g) * 150 + 40
    it = torch.rand(n, 5, generator=g)
    it[:, -1] = 0
    return dict(mz=mz, it=it, pmz=torch.tensor([200.0, 250.0]), M=torch.tensor([199.0, 249.0]), adduct=torch.tensor([0, -1]), inst=torch.tensor([0, 3]),
                ce=torch.tensor([20.0, float("nan")]), val=torch.tensor([0.7, 0.6]))


def test_net_shapes_and_the_hidden_analog():
    torch.manual_seed(0)
    net = A.build(32, 1, 1, 1, 2).eval()
    G = graphs(["CCO", "c1ccccc1O", "CCCCN", "CC(=O)O"])
    c = G.batch(torch.tensor([0, 1, 2, 3, 1, 0]))
    off = torch.tensor([False, False])
    on = torch.tensor([True, False])
    with torch.no_grad():
        x = net(spec(0), spec(1), G.batch(torch.tensor([0, 1])), c, on)
        y = net(spec(0), spec(2), G.batch(torch.tensor([2, 3])), c, on)
        h1 = net(spec(0), spec(1), G.batch(torch.tensor([0, 1])), c, off)
        h2 = net(spec(0), spec(2), G.batch(torch.tensor([2, 3])), c, off)
    assert x.shape == (2, 3) and torch.isfinite(x).all()
    assert not torch.allclose(x[0], y[0], atol=1e-5)  # a shown analog matters
    assert torch.allclose(x[1], y[1], atol=1e-5) and torch.allclose(h1, h2, atol=1e-5)  # a hidden one does not


def test_negs_are_isomers_and_lead_with_the_positive():
    mass = np.array([100.0] * 60 + [150.0] * 5)
    fp = np.random.default_rng(0).integers(0, 256, (65, 256), dtype=np.uint8)
    ok = np.ones(65, bool)
    ok[3] = False
    S = A.Negs(mass, ok, fp, "cpu", k=5, pool=16)
    c = S.draw(np.array([0, 7])).numpy()
    assert c.shape == (2, 6) and c[:, 0].tolist() == [0, 7] and (c < 60).all() and 3 not in c[:, 1:]
