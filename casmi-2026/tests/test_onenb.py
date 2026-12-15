"""src/casmi/lab/onenb.py: H-STACK1 in the notebook (12-04).

Written before the module. The notebook must give the lab's own order
(pack.cv -> train.score_cv -> stack.rescore) on a pack of the test built
without answers, and leave p5d1 as it is on any failure.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from casmi.lab import cvset, net, onenb, stack  # noqa: E402
from casmi.lab.names import NUM, RANKS  # noqa: E402

@pytest.fixture(autouse=True)
def keep_amp(monkeypatch):
    """onenb.precision() replaces train.amp: put it back after a test."""
    from casmi.lab import train

    monkeypatch.setattr(train, "amp", train.amp)


SMILES = ["CCO", "CCN", "CCCl", "c1ccccc1O", "CC(=O)O", "CCOC", "CNC",
          "OCCO", "CCC(=O)N", "c1ccncc1"]
TINY = dict(d=16, heads=2, spec_layers=1, mol_layers=1, cross=1, drop=0.0,
            n_peak=8)


def make_inputs(d):
    """Write a tiny test, the chain's list before post, its scored rows."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, subs, ours = [], [], []
    for i, m in enumerate(["m_a", "m_b", "m_c"]):
        for _ in range(2):
            mz = np.sort(rng.uniform(40, 200, 12))
            rows.append(dict(
                molecule_id=m, ms2_mzs=mz.tolist(),
                ms2_normalized_intensities=rng.uniform(0.01, 1, 12).tolist(),
                precursor_mz=210.0 + i, adduct="[M+H]+"))
        lst = SMILES[i:i + 6]
        subs.append((m, ";".join(lst)))
        for r, s in enumerate(SMILES[i:i + 5] + SMILES[i + 6:i + 8]):
            row = dict(molecule_id=m, smiles=s, metric_key=None,
                       baseline_rank=r + 1)
            for x in NUM:
                row[x] = float(rng.normal())
            for x in RANKS:
                row.setdefault(x, float(r + 1))
            ours.append(row)
    pd.DataFrame(rows).to_parquet(d / "test.parquet")
    pd.DataFrame(subs, columns=["molecule_id", "smiles"]).to_csv(
        d / "submission_before_post.csv", index=False)
    o = pd.DataFrame(ours)
    sys.path.insert(0, str(REPO / "tools"))
    import metric

    o["metric_key"] = [metric.ik14(s) for s in o.smiles]
    o.to_parquet(d / "neural_ours.parquet")
    # p5d1 = the list without the late candidates (as tools/p5drop.py)
    from casmi.lab import pack

    full = pack.read_list(d / "submission_before_post.csv")
    p5 = pack.without_late(full, o)
    pd.DataFrame([(m, ";".join(v)) for m, v in p5.items()],
                 columns=["molecule_id", "smiles"]).to_csv(
        d / "submission.csv", index=False)
    return d


def make_bundle(d, out_scale=0.0, seed=0):
    """Write a bundle: models/<id>/{config.json, model.pt}, stack/."""
    torch.manual_seed(seed)
    ids = ["t1", "t2"]
    for i in ids:
        f = d / "models" / i
        f.mkdir(parents=True)
        m = net.Ranker(TINY)
        torch.save({k: v.half() for k, v in m.state_dict().items()},
                   f / "model.pt")
        (f / "config.json").write_text(json.dumps(dict(model=TINY)))
    lists = ("ma5_base", "own_p5")
    n = 2 * len(lists) + 1 + 2 * len(NUM) + len(RANKS) + len(ids)
    c = dict(base="own_p5", width=8, layers=1, drop=0.0, bound=0.0)
    nets = []
    for _ in range(2):
        k = stack.Net(n, c)
        with torch.no_grad():
            k.out.weight.normal_(0, out_scale)
        nets.append(k)
    x = torch.zeros(1, 1, n)
    stack.save(d / "stack", nets, torch.zeros(n), torch.ones(n), c, ids,
               lists, x)
    (d / onenb.MARK).write_text("{}")
    return d


def test_zero_nets_give_p5d1_back(tmp_path):
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "bundle", out_scale=0.0)
    got = onenb.run(b, w, w / "test.parquet", tmp_path / "scratch")
    p5 = pd.read_csv(w / "submission.csv")
    assert list(got.molecule_id) == list(p5.molecule_id)
    # p5d1 first; a list shorter than 25 is followed by the other
    # candidates in reach, in the pack's order (as the lab scored it)
    for a, b in zip(got.smiles, p5.smiles, strict=True):
        a, b = a.split(";"), b.split(";")
        assert a[:len(b)] == b and len(a) == min(25, len(set(a)))


def test_the_order_is_the_labs(tmp_path):
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "bundle", out_scale=3.0, seed=1)
    got = onenb.run(b, w, w / "test.parquet", tmp_path / "scratch",
                    guard=1.0)
    sets = cvset.Sets(tmp_path / "scratch" / "cv", ["test"])
    z = np.load(tmp_path / "scratch" / "cv" / "test.npz")
    saved = stack.load(b / "stack")
    models = onenb.model_scores(sets, b / "models", saved["models"], "cpu")
    s = stack.rescore(saved, sets, models).numpy()
    for r, m in enumerate(z["m_id"]):
        rows = np.flatnonzero(z["c_mol"] == r)
        pos = sets.c_pos[rows]
        v = s[r, pos]
        keep = np.isfinite(v)
        order = rows[keep][np.lexsort((pos[keep], -v[keep]))]
        want = ";".join(z["c_smiles"][order][:25])
        assert got.set_index("molecule_id").smiles[m] == want
    assert not got.smiles.eq(pd.read_csv(w / "submission.csv").smiles).all()


def test_candidates_are_the_two_lists_and_the_scored(tmp_path):
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "bundle", out_scale=3.0, seed=2)
    got = onenb.run(b, w, w / "test.parquet", tmp_path / "scratch",
                    guard=1.0)
    full = pd.read_csv(w / "submission_before_post.csv")
    ours = pd.read_parquet(w / "neural_ours.parquet")
    for m, v in zip(got.molecule_id, got.smiles):
        allowed = set(full.set_index("molecule_id").smiles[m].split(";"))
        allowed |= set(ours[ours.molecule_id == m].smiles)
        assert set(v.split(";")) <= allowed


def test_too_many_new_firsts_keep_p5d1(tmp_path):
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "bundle", out_scale=50.0, seed=3)
    with pytest.raises(onenb.Refused):
        onenb.run(b, w, w / "test.parquet", tmp_path / "scratch",
                  guard=0.0)


def test_the_command_keeps_p5d1_on_any_failure(tmp_path):
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "bundle", out_scale=3.0, seed=1)
    (w / "neural_ours.parquet").unlink()
    before = (w / "submission.csv").read_text()
    rc = onenb.main([str(b), str(w), str(w / "test.parquet"),
                     str(tmp_path / "scratch"), "cpu"])
    assert rc != 0
    assert (w / "submission.csv").read_text() == before


def test_the_command_writes_the_new_order(tmp_path):
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "bundle", out_scale=3.0, seed=1)
    rc = onenb.main([str(b), str(w), str(w / "test.parquet"),
                     str(tmp_path / "scratch"), "cpu", "1.0"])
    assert rc == 0
    s = pd.read_csv(tmp_path / "scratch" / "submission.csv")
    assert list(s.molecule_id) == ["m_a", "m_b", "m_c"]
    assert s.smiles.str.split(";").str.len().max() <= 25


def test_fp32_on_a_gpu_without_bf16(monkeypatch):
    from casmi.lab import train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported",
                        lambda *a, **k: False)
    onenb.precision("cuda")
    with train.amp():
        assert not torch.is_autocast_enabled("cuda")


def test_a_failed_ice_stage_is_refused(tmp_path):
    w = make_inputs(tmp_path / "working")
    o = pd.read_parquet(w / "neural_ours.parquet")
    o["ice"] = np.nan
    o.to_parquet(w / "neural_ours.parquet")
    b = make_bundle(tmp_path / "bundle", out_scale=3.0, seed=1)
    with pytest.raises(onenb.Refused, match="ice"):
        onenb.run(b, w, w / "test.parquet", tmp_path / "scratch", guard=1.0)


def test_a_molecule_missing_before_the_post_keeps_its_list(tmp_path):
    w = make_inputs(tmp_path / "working")
    s = pd.read_csv(w / "submission.csv")
    s = pd.concat([s, pd.DataFrame(dict(molecule_id=["m_z"],
                                        smiles=["CCO;CCN"]))])
    s.to_csv(w / "submission.csv", index=False)
    b = make_bundle(tmp_path / "bundle", out_scale=3.0, seed=1)
    got = onenb.run(b, w, w / "test.parquet", tmp_path / "scratch",
                    guard=1.0)
    assert list(got.molecule_id)[-1] == "m_z"
    assert got.smiles.iloc[-1] == "CCO;CCN"


def test_too_little_memory_is_refused(tmp_path, monkeypatch):
    w = make_inputs(tmp_path / "working")
    b = make_bundle(tmp_path / "bundle", out_scale=3.0, seed=1)
    monkeypatch.setattr(onenb, "free_gb", lambda: 2.0)
    rc = onenb.main([str(b), str(w), str(w / "test.parquet"),
                     str(tmp_path / "scratch"), "cpu", "1.0"])
    assert rc != 0 and not (tmp_path / "scratch/submission.csv").exists()
