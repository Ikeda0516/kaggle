import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import own3 as O  # noqa: E402


def test_zscore_ignores_missing_and_flat():
    z = O.zscore([1.0, np.nan, 3.0])
    assert z[1] == 0 and z[0] == pytest.approx(-1) and z[2] == pytest.approx(1)
    assert O.zscore([2.0, 2.0, 2.0]).tolist() == [0, 0, 0]
    assert O.zscore([np.nan, 1.0]).tolist() == [0, 0]


def test_order_keeps_rank1_and_is_a_permutation():
    sig = np.array([-5.0, 0.0, 9.0, 1.0])
    o = O.order(sig, 1.0)
    assert o[0] == 0 and o[1] == 2 and sorted(o) == [0, 1, 2, 3]
    assert O.order(sig, 0.0).tolist() == [0, 1, 2, 3]
    assert O.order(np.zeros(0), 1.0).tolist() == []


def test_order_matches_neontune_form():
    sig = np.random.default_rng(0).normal(size=25)
    sc = -np.log1p(np.arange(25)) + 0.31 * sig
    assert O.order(sig, 0.31).tolist() == [0] + (1 + np.argsort(-sc[1:], kind="stable")).tolist()


def test_signal_gives_every_scorer_the_same_weight():
    a, b = np.array([1.0, 2, 3]), np.array([300.0, 200, 100])
    assert np.allclose(O.signal([a, b]), 0)
    assert np.allclose(O.signal([a]), O.zscore(a))


def test_rerank_same_candidates_and_untouched_without_scores():
    lists = {"m1": ["a", "b", "c", "d"], "m2": ["a", "b", "c"], "m3": ["a", "b"]}
    new, moved = O.rerank(lists, {"x": {"m1": np.array([0, 0, 0, 50.0]), "m3": np.array([0, 9.0])}}, 1.0)
    assert new["m1"][0] == "a" and new["m1"][1] == "d" and sorted(new["m1"]) == sorted(lists["m1"])
    assert new["m2"] == lists["m2"] and new["m3"] == lists["m3"] and moved == 1


def _test_table():
    return pd.DataFrame(dict(
        molecule_id=["p", "n", "bad"], ms2_mzs=[[50.0, 81.0], [60.0, 70.0], [50.0]], ms2_normalized_intensities=[[1.0, 0.25], [1.0, 1.0], [1.0]],
        adduct=["[M+H]+", "[M-H]-", "[M+XX]+"], ionization_mode=["positive", "negative", "positive"], instrument_type=["timsTOF"] * 3,
        precursor_mz=[181.0707, 179.0561, 100.0], collision_energy_ev=[[20.0, 40.0], [], None]))


def test_prepare_shifts_positive_mode_only():
    x, mol, ok = O.prepare(_test_table())
    assert ok.tolist() == [True, True, False] and mol.tolist() == ["p", "n", "bad"]
    assert x["mz"][0, 0] == pytest.approx(50 - O.MCORR, abs=1e-5) and x["mz"][1, 0] == pytest.approx(60.0)
    assert x["mz"][0, 2] == 0 and x["it"][0, :2].tolist() == pytest.approx([0.894427, 0.447214], abs=1e-5)
    assert x["M"][0] == pytest.approx(181.0707 - 1.007276 - O.MCORR, abs=2e-4)
    assert x["ce"][0] == 30 and np.isnan(x["ce"][1]) and np.isnan(x["ce"][2]) and x["inst"].tolist() == [0, 0, 0]


def test_fp_and_flare_scorers_run_on_cpu():
    import flare as L
    import fpmodel as F
    import torch

    torch.manual_seed(0)
    x, mol, ok = O.prepare(_test_table())
    by = O.rows_by_mol(mol, ok)
    lists = {"p": ["OCC1OC(O)C(O)C(O)C1O", "not a smiles", "CC(=O)Oc1ccccc1C(=O)O"], "bad": ["CCO", "CCC", "CCN"]}
    net = F.build_model(32, 1, 2, 10)
    rng = np.random.default_rng(0)
    table = {s: rng.integers(0, 2, 10).astype(np.float32) for s in lists["p"] if " " not in s}
    s = O.score_fp(dict(args=dict(d=32, layers=1, heads=2, nbits=10), model=net.state_dict()), lists, x, by, table.get, "cpu")
    assert set(s) == {"p"} and np.isnan(s["p"][1]) and np.isfinite(s["p"][[0, 2]]).all()
    with torch.no_grad():
        z = net.eval()(*O.tensors(x, by["p"], "cpu")).numpy()[0]
    assert s["p"][0] == pytest.approx(float(table[lists["p"][0]] @ z), abs=1e-4)
    m = L.make_model(32, 1, 1, 2)
    f = O.score_fl(dict(args=dict(d=32, slayers=1, mlayers=1, heads=2), model=m.state_dict()), lists, x, by, O.graph_fn("graph"), "cpu")
    assert set(f) == {"p"} and np.isnan(f["p"][1]) and np.isfinite(f["p"][[0, 2]]).all()


def test_graph_fn_fill_gives_the_same_graphs():
    smi = ["C" * n for n in range(1, 56)] + ["not a smiles"]
    a, b = O.graph_fn("pc", procs=2), O.graph_fn("pc")
    a.fill(smi)
    assert a("not a smiles") is None
    for s in smi[:6]:
        assert all(np.array_equal(p, q) for p, q in zip(a(s), b(s), strict=True))
