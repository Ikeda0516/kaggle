"""12-08 H-MULTIFAM: tests of exp/2026-12-08/multifam.py (rank-only features, ensemble, lists, small learners)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("multifam", ROOT / "exp/2026-12-08/multifam.py")
MF = importlib.util.module_from_spec(spec)
sys.modules["multifam"] = MF
spec.loader.exec_module(MF)


def test_last_at_or_before():
    assert MF.last_at_or_before([10, 13, 20], 15) == 13
    assert MF.last_at_or_before([10, 13, 20], 20) == 20
    assert MF.last_at_or_before([10, 13, 20], 9) == 10  # none at or before: the first one


def test_build_ranks_labels_and_order():
    lists = {"A": {("s", "m"): ["k1", "k2"]}, "B": {("s", "m"): ["k2", "k3"]}}
    rows = [("s", "m", "N2", "k2")]
    d = MF.build(rows, lists, ["A", "B"], "A")
    assert d["keys"] == ["k1", "k2", "k3"]  # the base's order first, then new keys in list order
    assert d["cols"] == ["rank_A", "rank_B", "rr_A", "rr_B", "n_lists", "mean_rr", "max_rr"]
    x = d["X"][1]  # k2
    assert list(x[:2]) == [2, 1]
    assert np.allclose(x[2:], [0.5, 1.0, 2, 0.75, 1.0])
    x3 = d["X"][2]  # k3: absent from A
    assert x3[0] == MF.ABSENT and x3[2] == 0.0 and x3[4] == 1
    assert list(d["y"]) == [0, 1, 0]
    assert list(d["gid"]) == [0, 0, 0]
    assert list(d["brank"]) == [1, 2, MF.ABSENT]


def test_build_duplicates_keep_first_position_and_top():
    lists = {"A": {("s", "m"): ["k1", "k1", "k2"] + [f"x{i}" for i in range(30)]}}
    d = MF.build([("s", "m", "N2", "k2")], lists, ["A"], "A")
    k = d["keys"]
    assert k.count("k1") == 1
    assert d["X"][k.index("k1")][0] == 1 and d["X"][k.index("k2")][0] == 3  # positions as rr_of counts them
    assert len(k) == 1 + 1 + (MF.TOP - 3)  # only the top 25 of a list enter


def test_build_missing_molecule_gives_empty_row():
    lists = {"A": {("s", "m"): ["k1"]}, "B": {}}
    d = MF.build([("s", "m", "N2", "k9"), ("s", "z", "N2", "k1")], lists, ["A", "B"], "A")
    assert list(d["gid"]) == [0]  # molecule z has no candidate at all
    assert d["y"].sum() == 0


def test_zmean_within_groups():
    gid = np.array([5, 5, 5, 7, 7])
    a = np.array([1.0, 2.0, 3.0, 4.0, 4.0])
    b = np.array([3.0, 2.0, 1.0, 1.0, 2.0])
    z = MF.zmean([a, b], gid)
    assert np.allclose(z[:3], [0, 0, 0])  # the two families cancel
    assert z[3] < z[4]  # a is constant in group 7 (z 0), b orders them
    assert np.allclose(MF.zmean([a], gid)[3:], [0, 0])


def test_to_lists_top_and_ties():
    rows = [("s", "m", "N2", "k2"), ("s", "n", "N2", "q")]
    gid = np.array([0, 0, 0, 1])
    keys = ["k1", "k2", "k3", "q"]
    score = np.array([1.0, 1.0, 0.5, 0.0])
    brank = np.array([2, 1, 3, 1])
    out = MF.to_lists(rows, gid, keys, score, brank, k=2)
    assert out[("s", "m")] == ["k2", "k1"]  # tie on score: the base's order
    assert out[("s", "n")] == ["q"]


def toy(n_mol=60, n_cand=6, seed=0):
    """List B puts the answer first; list A is noise."""
    rng = np.random.default_rng(seed)
    rows, la, lb = [], {}, {}
    for i in range(n_mol):
        ks = [f"m{i}k{j}" for j in range(n_cand)]
        ans = ks[int(rng.integers(n_cand))]
        rows.append(("s", f"m{i}", "N2", ans))
        la[("s", f"m{i}")] = list(rng.permutation(ks))
        lb[("s", f"m{i}")] = [ans] + [k for k in rng.permutation(ks) if k != ans]
    d = MF.build(rows, {"A": la, "B": lb}, ["A", "B"], "A")
    return rows, d


def first_right(rows, d, score, test_ids):
    out = MF.to_lists(rows, d["gid"], d["keys"], score, d["brank"])
    return sum(out[(rows[i][0], rows[i][1])][0] == rows[i][3] for i in test_ids)


@pytest.mark.parametrize("fam", ["linear", "ffm", "nn", "gbdt", "ert", "rf", "knn"])
def test_families_learn_the_obvious_list(fam):
    if fam == "gbdt":
        pytest.importorskip("lightgbm")
    if fam in ("linear", "ert", "rf", "knn"):
        pytest.importorskip("sklearn")
    if fam in ("ffm", "nn"):
        pytest.importorskip("torch")
    rows, d = toy()
    tr = d["gid"] < 45
    te = ~tr
    sc = MF.FAMILIES[fam](d["X"][tr], d["y"][tr], d["gid"][tr], d["X"][te], d["cols"], "cpu", fast=True)
    full = np.full(len(d["gid"]), -np.inf)
    full[te] = sc
    assert first_right(rows, d, full, range(45, 60)) >= 13


def test_unknown_family_is_reported_missing():
    st = MF.run_family("nope", None, None, None, None, [], "cpu")
    assert st["status"].startswith("missing")


def test_reinsert_keeps_p5_positions():
    p5 = ["a", "P1", "b", "c", "P2"]  # with P5: P1, P2 are P5's
    off = ["a", "b", "c", "d"]  # the same run without P5
    ens = ["c", "P1", "d", "a", "b"]  # the ensemble (it demoted nothing in particular)
    assert MF.reinsert(p5, off, ens, k=5) == ["c", "P1", "d", "a", "P2"]


def test_reinsert_short_ensemble_and_no_p5():
    assert MF.reinsert(["a", "P1"], ["a"], [], k=5) == ["P1"]  # nothing to fill: P5 keys kept
    assert MF.reinsert(["a", "b"], ["a", "b"], ["b", "a"], k=5) == ["b", "a"]  # no P5: the ensemble as is


def test_permute_within_keeps_each_molecule_s_labels_and_spares_other_rows():
    import numpy as np

    y = np.array([1, 0, 0, 0, 1, 0, 1, 0])
    gid = np.array([0, 0, 0, 1, 1, 1, 2, 2])
    mask = np.array([True] * 6 + [False] * 2)
    seen = set()
    for seed in range(20):
        z = MF.permute_within(y, gid, mask, seed=seed)
        for g in (0, 1):
            assert z[gid == g].sum() == y[gid == g].sum()
        assert list(z[6:]) == [1, 0]
        seen.add(tuple(z[:3]))
    assert len(seen) > 1
