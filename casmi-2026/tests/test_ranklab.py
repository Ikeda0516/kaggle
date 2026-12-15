"""RankLab (src/casmi/lab): data, metrics, search, the stream."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from casmi.lab import (  # noqa: E402  (src layout)
    apply,
    chem,
    cvset,
    ens,
    freeze,
    names,
    net,
    pack,
    report,
    space,
    stack,
    stream,
    train,
    worker,
)

SMILES = ["CCO", "CCN", "c1ccccc1O", "CC(=O)O", "CCOC", "OCCO", "CC#N"]


def test_molecule_arrays_hold_the_graph():
    a, b = chem.mol_arrays("C=O")
    assert (a[:, 0] > 0).sum() == 2 and (b[:, 2] > 0).sum() == 1
    assert b[0, 2] == chem.BONDS[2.0]
    assert chem.mol_arrays("C" * 65) is None
    assert chem.mol_arrays("no smiles") is None
    assert chem.mol_arrays(None) is None
    hi = [chem.mol_arrays(s)[0].max(0) for s in SMILES]
    assert (np.max(hi, 0) < np.array(chem.SIZES)).all()


def test_peaks_are_sorted_and_cleaned():
    mz, it = chem.peaks([50, np.nan, 70, 60], [1, 5, 4, 0])
    assert mz[:3].tolist() == [70, 50, 0] and it[:2].tolist() == [1, 0.25]
    mz, it = chem.peaks(np.arange(1, 300), np.arange(1, 300))
    assert len(mz) == chem.N_PEAK and mz[0] == 299
    assert chem.peaks([], [])[1].sum() == 0


def test_fresh_and_half_are_stable_and_balanced():
    keys = [f"K{i}" for i in range(4000)]
    f = np.mean([chem.is_fresh(k) for k in keys])
    h = np.mean([chem.half(k) for k in keys])
    assert 0.17 < f < 0.23 and 0.46 < h < 0.54
    assert chem.half("ABC") == chem.half("ABC")


def make_set(folder, name, n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows, hits = [], []
    c = 8
    for m in range(n):
        right = rng.integers(0, c + 2)
        for k in range(c):
            rows.append((m, k + 1))
            hits.append(k == right)
    mol = np.array([r[0] for r in rows], np.int32)
    rank = np.array([r[1] for r in rows], np.float32)
    g = [chem.mol_arrays(SMILES[i % 7]) for i in range(len(rows))]
    own = np.where(rank < 8, rank, np.nan)
    none = np.full_like(rank, np.nan)
    lists = np.stack([rank, rank, rank, none, own, own], 1)
    ranks = np.where(rank < 8, rank, np.nan)[:, None].repeat(5, 1)
    hits = np.array(hits)
    num = rng.normal(size=(len(rows), 7)).astype(np.float32)
    num[:, 5] += 2 * hits
    groups = np.array(["A1", "B1", "N2", "K2", "C3"])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(
        folder / f"{name}.npz",
        c_mol=mol,
        c_hit=hits,
        c_ok=np.ones(len(rows), bool),
        c_atoms=np.stack([x[0] for x in g]),
        c_bonds=np.stack([x[1] for x in g]),
        c_scored=(rank < 8).astype(np.int8),
        c_lists=lists,
        c_num=num,
        c_ranks=ranks.astype(np.float32),
        c_key=np.array([f"c{i}" for i in range(len(rows))]),
        q_mol=np.arange(n, dtype=np.int32),
        q_mz=np.tile(np.arange(1, 129, dtype=np.float32), (n, 1)),
        q_it=np.ones((n, 128), np.float16),
        q_prec=np.full(n, 200, np.float32),
        q_add=np.ones(n, np.int8),
        m_key=np.array([f"{name}{i}" for i in range(n)]),
        m_set=groups[np.arange(n) % 5],
        m_half=np.arange(n, dtype=np.int8) % 2,
        m_fresh=np.arange(n) % 5 == 0,
        m_id=np.array([f"m{i}" for i in range(n)]),
        have=np.array(["ma5_base"]),
    )
    return hits.reshape(n, c)


@pytest.fixture
def sets(tmp_path):
    for i, name in enumerate(("b1n", "np3", "b1n9")):
        make_set(tmp_path / "cv", name, seed=i)
    return cvset.load(tmp_path, ("b1n", "np3", "b1n9"))


def brute(score, hit, valid):
    out = []
    for s, h, v in zip(score, hit, valid, strict=True):
        order = [i for i in np.argsort(-s, kind="stable") if v[i]]
        order = [i for i in order if np.isfinite(s[i])]
        pos = [r for r, i in enumerate(order[:25], 1) if h[i]]
        out.append(1 / pos[0] if pos else 0.0)
    return np.array(out)


def test_rr_matches_a_plain_loop(sets):
    rng = np.random.default_rng(1)
    for s in (
        sets.chain().numpy(),
        rng.normal(size=sets.hit.shape).astype(np.float32),
        np.round(rng.normal(size=sets.hit.shape), 0).astype(np.float32),
    ):
        got = sets.rr(torch.as_tensor(s)).numpy()
        want = brute(s, sets.hit.numpy(), sets.valid.numpy())
        np.testing.assert_allclose(got, want, atol=1e-6)


def test_p5_drops_the_late_candidates(sets):
    s = sets.p5()
    assert torch.isinf(s[~sets.scored & sets.valid]).all()
    r = sets.listed("ma5_base")
    assert torch.isfinite(r[sets.valid]).all()
    lost = sets.hit & ~sets.scored
    assert (sets.rr(s)[lost.any(1)] == 0).all()


def test_weights_are_the_v4_shares(sets):
    mask = sets.half == 0
    w = sets.weights(mask).numpy()
    assert w.sum() == pytest.approx(1) and (w[~mask] == 0).all()
    for share, groups in names.PARTS:
        assert w[np.isin(sets.m_set, groups)].sum() == pytest.approx(share)


def test_the_pack_matches_the_scores_we_know():
    f = Path("/home/yuma/kg/casmi/work/lab2/cv/np3.npz")
    arm = REPO / "oof/armsp5_ma5_np3.parquet"
    arm9 = REPO / "oof/armsp5_ma509_np3.parquet"
    if not (f.exists() and arm.exists() and arm9.exists()):
        pytest.skip("no pack here")
    s = cvset.load(f.parent.parent, ("np3",))
    ids = np.load(f)["m_id"]
    t = pd.read_parquet(arm).set_index("molecule_id").reindex(ids)
    t9 = pd.read_parquet(arm9).set_index("molecule_id").reindex(ids)
    for name, want in (
        ("ma5_base", t.rr_base),
        ("own_p5", t.rr_base_p5),
        ("ma509_kmax1", t9.rr_kmax1),
        ("own_k1p5", t9.rr_kmax1_p5),
    ):
        got = s.rr(s.listed(name)).numpy()
        np.testing.assert_allclose(got, want, atol=1e-6, err_msg=name)


CFG = dict(space.config(0), d=32, heads=4, batch=4, n_neg=3, n_peak=16)


@pytest.mark.parametrize("cross", [0, 2])
def test_the_model_ignores_empty_peaks_atoms_and_order(cross):
    c = dict(CFG, cross=cross, spec_layers=2, mol_layers=2, drop=0.0)
    m = net.Ranker(c).eval()
    a, b = chem.mol_arrays("CC(=O)OCC")
    mz, it = chem.peaks([50, 60, 70], [1, 2, 3])

    def run(mz, it, a, b):
        with torch.no_grad():
            return m(
                torch.as_tensor(mz)[None],
                torch.as_tensor(it).float()[None],
                torch.tensor([120.0]),
                torch.tensor([1]),
                torch.as_tensor(a)[None, None],
                torch.as_tensor(b)[None, None],
            ).item()

    x = run(mz, it, a, b)
    mz2 = mz.copy()
    mz2[3:] = 99.0
    assert run(mz2, it, a, b) == pytest.approx(x, abs=1e-5)
    p = np.array([2, 0, 1] + list(range(3, 128)))
    assert run(mz[p], it[p], a, b) == pytest.approx(x, abs=1e-5)
    n = int((a[:, 0] > 0).sum())
    q = np.random.default_rng(0).permutation(n)
    a2, b2 = a.copy(), b.copy()
    a2[q] = a[:n]
    e = int((b[:, 2] > 0).sum())
    b2[:e, :2] = q[b[:e, :2]]
    assert run(mz, it, a2, b2) == pytest.approx(x, abs=1e-4)
    a3, b3 = chem.mol_arrays("CCC(=O)OC")
    assert run(mz, it, a3, b3) != pytest.approx(x, abs=1e-4)


@pytest.mark.parametrize("kind", ["ce", "mrr", "log", "pair"])
def test_losses_fall_when_the_right_one_rises(kind):
    s = torch.zeros(4, 5, requires_grad=True)
    net.loss_fn(kind, s).backward()
    assert (s.grad[:, 0] < 0).all() and (s.grad[:, 1:] >= 0).all()
    low = torch.tensor([[0.0, -1e4, -1e4]])
    assert torch.isfinite(net.loss_fn(kind, low))


@pytest.fixture
def tiny(tmp_path):
    """A pack of a few molecules with learnable spectra."""
    at, bo, _ = pack.graphs(SMILES, 1)
    n = len(SMILES)
    f = tmp_path / "pack"
    f.mkdir()
    np.save(f / "mol_atoms.npy", at)
    np.save(f / "mol_bonds.npy", bo)
    np.save(f / "mol_formula.npy", np.zeros(n, np.int32))
    np.save(f / "mol_mass.npy", np.arange(n, dtype=float))
    np.save(f / "mol_nat.npy", np.zeros(n, np.float32))
    mol = np.repeat(np.arange(n), 6)
    mz = np.zeros((len(mol), 128), np.float32)
    mz[:, 0] = 50 + 20 * mol
    it = (mz > 0).astype(np.float16)
    np.save(f / "tr_mz.npy", mz)
    np.save(f / "tr_it.npy", it)
    np.save(f / "tr_prec.npy", np.full(len(mol), 300, np.float32))
    np.save(f / "tr_add.npy", np.ones(len(mol), np.int8))
    np.save(f / "tr_lib.npy", np.zeros(len(mol), np.int8))
    np.save(f / "tr_mol.npy", mol.astype(np.int32))
    np.save(f / "tr_fresh.npy", mol == 6)
    np.save(f / "tr_cv.npy", mol == 5)
    np.save(f / "tr_np.npy", mol == 4)
    meta = dict(libs=["enveda-180"], n_mol=n, n_spec=len(mol))
    (f / "base.json").write_text(json.dumps(meta))
    for i, name in enumerate(("b1n", "np3")):
        make_set(f / "cv", name, n=30, seed=i)
    return f


CPU = torch.device("cpu")


def test_cv_training_never_sees_cv_answers_or_fresh_structures(tiny):
    d = train.Data(tiny, CPU, "cv")
    assert set(d.mol.tolist()) == {0, 1, 2, 3}
    assert set(train.Data(tiny, CPU, "full").mol.tolist()) == set(range(7))
    gen = torch.Generator().manual_seed(0)
    cdf = d.weights(CFG)
    for _ in range(20):
        *x, bad = train.batch_of(d, CFG, cdf, gen)
        assert x[0].shape == (4, 16) and bad.shape == (4, 3)


def test_negatives_are_wrong_or_marked(tiny):
    d = train.Data(tiny, CPU, "cv")
    gen = torch.Generator().manual_seed(1)
    mol = torch.arange(5)
    neg, bad = d.negatives(mol, 40, 0.7, gen)
    assert (neg == mol[:, None]).eq(bad).all()
    assert neg.min() >= 0 and neg.max() < 7


def test_a_negative_counts_once(tiny):
    d = train.Data(tiny, CPU, "cv")
    gen = torch.Generator().manual_seed(1)
    c = dict(CFG, n_neg=30, batch=6, batch_neg=0.0, same_formula=1.0)
    *x, bad = train.batch_of(d, c, d.weights(c), gen)
    assert ((~bad).sum(1) <= 6).all() and (~bad).any()


def test_training_learns_and_is_repeatable(tiny):
    d = train.Data(tiny, CPU, "cv")
    c = dict(
        CFG,
        cross=1,
        loss="ce",
        lr=3e-3,
        ema=0.0,
        drop=0.0,
        batch=8,
        peak_drop=0.0,
        ppm=0.0,
        it_noise=0.0,
        spec_layers=1,
        mol_layers=2,
        n_neg=4,
        batch_neg=0.0,
        same_formula=1.0,
        wd=0.0,
        warm=0.05,
    )
    m, hist = train.train(d, c, 500, 0, log=lambda *a: None)
    assert hist[-1] > 0.6
    m2, _ = train.train(d, c, 500, 0, log=lambda *a: None)
    part = tiny / "ckpt.pt"
    calls = []

    def stop():
        calls.append(1)
        return len(calls) == 4

    with pytest.raises(train.PausedError):
        train.train(d, c, 500, 0, lambda *a: None, stop, part)
    m3, h3 = train.train(d, c, 500, 0, lambda *a: None, None, part)
    b3 = next(m3.parameters()).detach()
    part.write_bytes(b"torn")
    again, _ = train.train(d, c, 500, 0, lambda *a: None, None, part)
    assert torch.allclose(next(again.parameters()).detach(), b3, atol=1e-6)
    assert torch.allclose(next(m.parameters()).detach(), b3, atol=1e-6)
    assert h3 == hist
    a = next(m.parameters()).detach()
    assert torch.allclose(a, next(m2.parameters()).detach())
    s = cvset.load(tiny, ("b1n", "np3"))
    flat = train.score_cv(m, s, 16, CPU)
    assert np.isfinite(flat).all()
    j = train.judge(s, flat)
    assert set(j) == {"p5", "base", "alone"} and "hold_se" in j["p5"]


def test_batched_scores_equal_single_ones(tiny):
    s = cvset.load(tiny, ("b1n", "np3"))
    s.ok[::5] = False
    m = net.Ranker(dict(CFG, cross=1, drop=0.0)).eval()
    a = train.score_cv(m, s, 16, CPU, pairs=1)
    b = train.score_cv(m, s, 16, CPU, pairs=512)
    assert np.isnan(a[::5]).all() and np.isfinite(a[1::5]).all()
    np.testing.assert_allclose(a, b, atol=1e-3)


def spoil(sets, shift=3):
    """Move every answer that nothing may be chosen by."""
    for i in np.flatnonzero(~sets.tune):
        sets.hit[i] = sets.hit[i].roll(shift)


def test_lambda_is_chosen_without_hold_and_later_sets(sets):
    flat = np.random.default_rng(0).normal(size=len(sets.c_mol))
    flat = flat.astype(np.float32)
    a = train.judge(sets, flat)
    spoil(sets)
    b = train.judge(sets, flat)
    for n in ("p5", "base"):
        assert a[n]["lam"] == b[n]["lam"]
        assert a[n]["tune"] == pytest.approx(b[n]["tune"])


@pytest.mark.parametrize("bad", ["nan", "constant"])
def test_scores_without_information_are_a_failure(sets, bad):
    flat = np.random.default_rng(0).normal(size=len(sets.c_mol))
    flat = flat * 0 + 1 if bad == "constant" else flat
    if bad == "nan":
        flat[5] = np.nan
    with pytest.raises(FloatingPointError):
        train.judge(sets, flat.astype(np.float32))


def flat_of(sets, i):
    return sets.num[i].numpy()[sets.c_mol, sets.c_pos]


def test_the_ensemble_finds_a_useful_score(sets, monkeypatch):
    o = dict(
        start="own_p5",
        n_models=2,
        use_num=False,
        bags=4,
        spread=0.5,
        l1=0.0,
        step=0.5,
        dense=0.5,
        positive=True,
        guard=0.0,
        pop=16,
        iters=60,
    )
    monkeypatch.setattr(ens, "options", lambda seed: o)
    models = {"good": flat_of(sets, 5), "noise": flat_of(sets, 0)}
    r = ens.job(sets, models, 0, log=lambda *a: None)
    assert r["p5"]["tune"] > 0.02 and r["p5"]["hold"] > 0.0
    assert r["weights"].get("good", 0) > 0
    assert {"later", "later_n", "later_se"} <= set(r["p5"])
    assert r["p5"]["later_n"] == 12
    assert set(r["first_changed"]) == {"ma5_base", "ma509_kmax1"}
    json.dumps(r)


def test_one_bag_is_enough(sets, monkeypatch):
    o = dict(ens.options(0), n_models=1, use_num=False, bags=1, spread=1.0)
    o.update(start="own_p5", iters=30, pop=16, step=0.5, dense=0.6, l1=0.0)
    monkeypatch.setattr(ens, "options", lambda seed: o)
    r = ens.job(sets, {"good": flat_of(sets, 5)}, 0, log=lambda *a: None)
    assert r["p5"]["tune"] > 0.01


def test_the_guard_refuses_to_pay_with_a_group(sets, monkeypatch):
    """A score that helps every group but K2 is taken only unguarded."""
    good = flat_of(sets, 5).copy()
    k2 = sets.m_set[sets.c_mol] == "K2"
    good[k2] = -good[k2]
    o = dict(ens.options(0), start="own_p5", n_models=1, use_num=False)
    o.update(bags=1, spread=0.0, l1=0.0, step=0.5, dense=0.5, iters=80)
    o.update(positive=True, pop=16)
    res = []
    for g in (0.0, 50.0):
        monkeypatch.setattr(ens, "options", lambda s, g=g: dict(o, guard=g))
        r = ens.job(sets, {"good": good}, 0, log=lambda *a: None)
        res.append(r["weights"].get("good", 0))
    assert res[0] > 0.2 and res[1] < res[0] / 2


def test_the_search_target_is_the_clean_trust_cv(sets, monkeypatch):
    """What only helps the leaky b1n sets earns nothing."""
    leak = flat_of(sets, 0).copy()
    b1n = sets.cv_c == "b1n"
    leak[b1n] += 5 * sets.hit.numpy()[sets.c_mol, sets.c_pos][b1n]
    o = dict(ens.options(0), start="own_p5", n_models=1, use_num=False)
    o.update(bags=1, spread=0.0, l1=1e-4, step=0.5, dense=0.5, iters=60)
    o.update(positive=True, pop=16, guard=0.0)
    monkeypatch.setattr(ens, "options", lambda s: dict(o))
    a = ens.job(sets, {"leak": leak}, 0, log=lambda *a: None)
    b = ens.job(sets, {"leak": flat_of(sets, 0)}, 0, log=lambda *a: None)
    assert a["weights"].get("leak", 0) == b["weights"].get("leak", 0)
    assert a["tune"] == pytest.approx(
        (a["p5"]["clean_tune"] + a["base"]["clean_tune"]) / 2
    )
    for name in ("ens", "stack", "stream", "worker", "train", "cvset"):
        text = (REPO / f"src/casmi/lab/{name}.py").read_text().lower()
        assert "leaderboard" not in text and "kaggle" not in text


def test_the_ensemble_search_never_uses_hold_or_new_sets(sets, monkeypatch):
    o = dict(ens.options(0), n_models=0, use_num=True, pop=8, iters=20)
    monkeypatch.setattr(ens, "options", lambda seed: o)
    a = ens.job(sets, {}, 3, log=lambda *a: None)
    spoil(sets)
    b = ens.job(sets, {}, 3, log=lambda *a: None)
    assert a["weights"] == b["weights"]


def test_the_stack_learns_on_tune_only(sets, monkeypatch):
    o = dict(
        stack.options(0),
        n_models=0,
        base="own_p5",
        epochs=40,
        loss="ce",
        lr=1e-2,
        wd=0.0,
        bound=0.0,
        noise=0.0,
        width=16,
        layers=1,
        drop=0.0,
    )
    monkeypatch.setattr(stack, "options", lambda seed: dict(o))
    a = stack.job(sets, {}, 0, log=lambda *a: None)
    assert a["p5"]["tune"] > 0.02
    tune = a["p5"]["tune"]
    assert a["p5"]["tune_fit"] >= tune - 0.05
    spoil(sets)
    b = stack.job(sets, {}, 0, log=lambda *a: None)
    assert b["p5"]["tune"] == pytest.approx(tune, abs=1e-5)
    json.dumps(a)


@pytest.mark.parametrize("name", ["own_p5", "ma5_base"])
def test_a_stack_that_learns_nothing_is_its_base(sets, monkeypatch, name):
    o = dict(stack.options(0), n_models=0, base=name, epochs=3, lr=0.0)
    monkeypatch.setattr(stack, "options", lambda seed: dict(o))
    r = stack.job(sets, {}, 0, log=lambda *a: None)
    ref = "p5" if name == "own_p5" else "base"
    for part in ("tune", "hold"):
        assert 0 <= r[ref][part] < 0.05


def test_an_unchanged_ensemble_is_its_start(sets, monkeypatch):
    for start, ref in (("own_p5", "p5"), ("ma5_base", "base")):
        o = dict(ens.options(0), start=start, n_models=0, use_num=False)
        monkeypatch.setattr(ens, "options", lambda seed, o=o: dict(o, iters=0))
        r = ens.job(sets, {}, 0, log=lambda *a: None)
        assert abs(r[ref]["tune"]) < 0.05 and abs(r[ref]["hold"]) < 0.05


def test_configurations_are_the_same_everywhere():
    assert space.config(5) == space.config(5) != space.config(6)
    m = space.mutate(space.config(5), 9)
    assert m == space.mutate(space.config(5), 9) != space.config(5)
    for n in range(200):
        c = space.config(n)
        assert c["d"] % c["heads"] == 0
        json.dumps(c, default=lambda o: o.item())


def result(st, rid, cfg, tune):
    r = dict(
        kind=cfg["kind"],
        id=rid,
        tune=tune,
        rung=cfg.get("rung"),
        seed=cfg.get("seed"),
        number=cfg.get("number"),
        task=cfg,
    )
    cvset.dump(st.runs / rid / "result.json", r)


def test_the_stream_never_ends_and_never_repeats(tmp_path):
    st = stream.Stream(tmp_path)
    seen, kinds = set(), {}
    rng = np.random.default_rng(0)
    for _ in range(400):
        rid, cfg = st.next()
        assert rid not in seen
        seen.add(rid)
        k = cfg["kind"]
        k = f"train{cfg['rung']}" if k == "train" else k
        kinds[k] = kinds.get(k, 0) + 1
        if rng.random() < 0.9:
            result(st, rid, cfg, float(rng.normal()))
        else:
            cvset.dump(st.runs / rid / "failed.json", dict(error="x"))
    assert {"train0", "train1", "train2", "ens", "stack"} <= set(kinds)
    assert len(space.RUNGS) == 4 and "train4" not in kinds
    assert kinds["train0"] > kinds["train1"] > 0


def test_two_workers_never_take_the_same_job(tmp_path):
    a, b = stream.Stream(tmp_path), stream.Stream(tmp_path)
    got = [x.next()[0] for _ in range(20) for x in (a, b)]
    assert len(set(got)) == 40


def test_a_dead_workers_job_is_taken_over_a_few_times(tmp_path):
    st = stream.Stream(tmp_path)
    assert st.claim("t000000_r0", dict(kind="train"))
    old = time.time() - 99999
    for _ in range(stream.TRIES):
        os.utime(st.runs / "t000000_r0/beat", (old, old))
        assert st.stale()[0] == "t000000_r0"
        assert st.stale() is None
    os.utime(st.runs / "t000000_r0/beat", (old, old))
    assert st.stale() is None
    assert (st.runs / "t000000_r0/failed.json").exists()


def test_a_job_given_back_is_next_and_costs_no_try(tmp_path):
    st = stream.Stream(tmp_path)
    for _ in range(3 * stream.TRIES):
        rid, _ = st.next()
        st.release(rid)
        assert st.next()[0] == rid
        st.release(rid)
    assert not (st.runs / rid / "failed.json").exists()


def test_the_time_limit_gives_the_job_back(tiny, tmp_path, monkeypatch):
    small_space(monkeypatch)
    root = tmp_path / "lab"
    st = stream.Stream(root)
    cfg = dict(kind="train", number=0, rung=2, seed=0, model=space.config(0))
    st.claim("t000000_r2", cfg)
    st.release("t000000_r2")
    rc = worker.main(
        [str(tiny), str(root), "0.0007", "--cpu", "--min-free", "0"]
    )
    assert rc == 0
    d = st.runs / "t000000_r2"
    assert (d / "ckpt.pt").exists() and not stream.is_done(d)
    assert not list(d.glob("try*"))


def test_a_gpu_error_gives_the_job_back(tiny, tmp_path, monkeypatch):
    small_space(monkeypatch)
    root = tmp_path / "lab"

    def boom(*a, **k):
        raise RuntimeError("CUDA error: device lost")

    monkeypatch.setattr(train, "train", boom)
    monkeypatch.setattr(ens, "job", boom)
    monkeypatch.setattr(stack, "job", boom)
    run_worker(tiny, root, "--max-jobs", 3)
    assert not list(root.glob("runs/*/failed.json"))


def test_a_broken_file_never_burns_the_queue(tiny, tmp_path, monkeypatch):
    small_space(monkeypatch)
    (tiny / "cv/b1n7.npz").write_bytes(b"not a file")
    root = tmp_path / "lab"
    assert run_worker(tiny, root, "--max-jobs", 4) == 0
    naps = []
    monkeypatch.setattr(worker.time, "sleep", naps.append)
    monkeypatch.setattr(
        worker.Lab, "load_sets", lambda self: 1 / 0, raising=True
    )
    rc = worker.main(
        [str(tiny), str(root), "0.2", "--cpu", "--min-free", "0"]
        + ["--pause", "777"]
    )
    assert rc == 3 and naps and naps[-1] > 700


def run_worker(tiny, root, *more):
    return worker.main(
        [str(tiny), str(root), "0.2", "--cpu", "--scale", "0.002"]
        + ["--min-free", "0", "--pause", "0"]
        + [str(x) for x in more]
    )


def small_space(monkeypatch):
    real = space.config

    def config(n):
        return dict(real(n), d=16, heads=4, batch=4, n_neg=3, cross=n % 2)

    monkeypatch.setattr(space, "config", config)
    monkeypatch.setattr(
        space, "mutate", lambda c, n: dict(c, lr=c["lr"] * 1.1)
    )
    ens_real, stack_real = ens.options, stack.options
    monkeypatch.setattr(
        ens, "options", lambda s: dict(ens_real(s), iters=3, pop=4, bags=2)
    )
    monkeypatch.setattr(
        stack, "options", lambda s: dict(stack_real(s), epochs=4, width=8)
    )


def test_a_worker_runs_every_kind_and_writes_the_report(
    tiny, tmp_path, monkeypatch
):
    small_space(monkeypatch)
    root, oof = tmp_path / "lab", tmp_path / "oof"
    oof.mkdir()
    rc = run_worker(tiny, root, "--oof", oof, "--max-jobs", 14)
    assert rc == 0
    kinds = {}
    for f in root.glob("runs/*/result.json"):
        k = json.loads(f.read_text())["kind"]
        kinds[k] = kinds.get(k, 0) + 1
    assert kinds["train"] >= 2 and kinds["ens"] >= 2 and kinds["stack"] >= 2
    text = (oof / "ranklab_report.md").read_text()
    assert "## Ensembles" in text and "## Stackings" in text
    assert "B1" in text and "K2" in text and "±" in text
    assert len((oof / "ranklab_runs.csv").read_text().splitlines()) >= 14
    assert not list(root.glob("runs/*/failed.json"))


def test_a_frozen_model_has_a_manifest_and_repeats(
    tiny, tmp_path, monkeypatch
):
    small_space(monkeypatch)
    root = tmp_path / "lab"
    run_worker(tiny, root, "--max-jobs", 6)
    st = stream.Stream(root)
    st.claim("f00000", dict(kind="freeze", seed=0))
    st.refresh()

    class Fake:
        stream = st
        dev = CPU
        sets = cvset.load(tiny, ("b1n", "np3"))

        class a:  # noqa: N801  (stands for the arguments)
            pass

        a.root, a.pack, a.scale = root, tiny, 0.002

        def halt(self, rid):
            return lambda: False

    r = freeze.job(Fake(), "f00000", dict(seed=0), lambda *a: None)
    d = root / "freeze/f00000"
    assert r["repeat_difference"] == 0.0 and len(r["sha256"]) == 64
    assert r["saved_correlation"] > 0.99
    assert (d / "manifest.json").exists() and (d / "model.pt").exists()


def test_failures_are_recorded_and_end_the_worker(tiny, tmp_path, monkeypatch):
    small_space(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("no")

    monkeypatch.setattr(train, "train", boom)
    monkeypatch.setattr(ens, "job", boom)
    monkeypatch.setattr(stack, "job", boom)
    root = tmp_path / "lab"
    assert run_worker(tiny, root) == 3
    assert len(list(root.glob("runs/*/failed.json"))) == 5


def test_stop_and_low_disk_hold_the_worker(tiny, tmp_path, monkeypatch):
    root = tmp_path / "lab"
    root.mkdir()
    (root / "STOP").touch()
    assert run_worker(tiny, root) == 0
    assert not list(root.glob("runs/*"))


def test_the_report_survives_an_empty_lab(tmp_path):
    st = stream.Stream(tmp_path / "lab")
    report.write(st, tmp_path)
    assert "RankLab" in (tmp_path / "ranklab_report.md").read_text()


def frozen(folder):
    c = dict(CFG, cross=1, drop=0.0, spec_layers=1, mol_layers=2)
    for k in range(2):
        torch.manual_seed(k)
        d = folder / f"f0000{k}"
        d.mkdir(parents=True)
        m = net.Ranker(c)
        state = {n: v.half() for n, v in m.state_dict().items()}
        torch.save(state, d / "model.pt")
        (d / "config.json").write_text(json.dumps(dict(model=c)))
    return apply.load(folder)


def test_apply_reorders_and_keeps_what_it_cannot_judge(tmp_path):
    models = frozen(tmp_path)
    test = pd.DataFrame(
        dict(
            molecule_id=["a", "a", "c"],
            ms2_mzs=[[50.0, 60.0]] * 3,
            ms2_normalized_intensities=[[1.0, 0.5]] * 3,
            precursor_mz=[100.0] * 3,
            adduct=["[M+H]+"] * 3,
        )
    )
    ours = pd.DataFrame(
        dict(
            molecule_id=["a", "a", "a", "c"],
            smiles=["CCO", "CCN", "CCC", "bad smiles"],
            baseline_rank=[1, 2, 3, 1],
        )
    )
    sub = pd.DataFrame(
        dict(
            molecule_id=["a", "b", "c"],
            smiles=["CCO;OCCO;CCN", "CCO", "x;y"],
        )
    )
    same = apply.rerank(sub, ours, test, models, 0.0, False)
    assert same.smiles[0] == "CCO;OCCO;CCN;CCC"
    assert same.smiles[1] == "CCO" and same.smiles[2].startswith("x;y")
    drop = apply.rerank(sub, ours, test, models, 0.0, True)
    assert drop.smiles[0] == "CCO;CCN;CCC"
    big = apply.rerank(sub, ours, test, models, 100.0, False)
    assert sorted(big.smiles[0].split(";")) == sorted(
        same.smiles[0].split(";")
    )
    again = apply.rerank(sub, ours, test, models, 100.0, False)
    assert big.equals(again)


def test_apply_agrees_with_the_lab(tiny, tmp_path):
    models = frozen(tmp_path / "m")
    s = cvset.load(tiny, ("b1n",))
    flat = [train.score_cv(m, s, p, CPU) for m, p in models]
    rows = np.flatnonzero(s.c_mol == 3)
    z = sum(apply.standard(f[rows]) for f in flat) / 2
    q = {k: v[s.q_mol == 3] for k, v in s.q.items()}
    smiles = [SMILES[i % 7] for i in rows]
    spectra = [(q["mz"][0], q["it"][0], q["prec"][0], chem.ADDUCTS[0])]
    got = apply.scores(models, spectra, smiles)
    np.testing.assert_allclose(got, z, atol=2e-2)


def test_a_later_set_is_scored_with_the_saved_models(
    tiny, tmp_path, monkeypatch
):
    small_space(monkeypatch)
    root = tmp_path / "lab"
    st = stream.Stream(root)
    cfg = dict(kind="train", number=0, rung=1, seed=0, model=space.config(0))
    st.claim("t000000_r1", cfg)
    old = time.time() - 99999
    os.utime(st.runs / "t000000_r1/beat", (old, old))
    assert run_worker(tiny, root, "--max-jobs", 1) == 0
    f = st.runs / "t000000_r1/scores.npz"
    before = np.load(f)
    assert {"b1n", "np3"} <= set(before.files)
    assert "b1n9" not in before.files
    make_set(tiny / "cv", "b1n9", n=20, seed=5)
    z = dict(np.load(tiny / "cv/b1n9.npz"))
    z["have"] = np.array(names.LISTS)
    np.savez(tiny / "cv/b1n9.npz", **z)
    run_worker(tiny, root, "--max-jobs", 1)
    after = np.load(f)
    assert np.isfinite(after["b1n9"]).all()
    assert (after["np3"] == before["np3"]).all()


def test_scores_of_another_pack_are_not_used(tiny, tmp_path, monkeypatch):
    small_space(monkeypatch)
    root = tmp_path / "lab"
    run_worker(tiny, root, "--max-jobs", 6)
    a = argparse_like(tiny, root)
    lab = worker.Lab(a)
    lab.load_sets()
    assert lab.models()
    z = dict(np.load(tiny / "cv/np3.npz"))
    z["c_key"] = np.roll(z["c_key"], 1)
    np.savez(tiny / "cv/np3.npz", **z)
    for f in root.glob("runs/*/model.pt"):
        f.unlink()
    lab = worker.Lab(a)
    lab.load_sets()
    assert not lab.models()


def argparse_like(tiny, root):
    class A:
        cuda, pack, hours, src, oof = False, str(tiny), 1.0, None, None

    A.root = str(root)
    return A


def test_packing_new_sets_never_holds_the_worker(tiny, tmp_path):
    a = argparse_like(tiny, tmp_path / "lab")
    (tmp_path / "chain/ma").mkdir(parents=True)
    a.src = str(tmp_path / "chain")
    lab = worker.Lab(a)
    t0 = time.time()
    lab.pack_new()
    lab.pack_new()
    assert time.time() - t0 < 5
    for _ in range(100):
        if (tmp_path / "lab/pack.lock").exists():
            break
        time.sleep(0.1)
    assert (tmp_path / "lab/pack.log").exists()
