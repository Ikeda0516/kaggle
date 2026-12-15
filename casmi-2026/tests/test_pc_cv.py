"""12-09 H-PCLOUD: exp/2026-12-09/pc_cv.py re-ranks the chain's 25 with the point-cloud forward model as registered in PLAN.md."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09"), str(ROOT / "exp/2026-12-08"), str(ROOT / "tools")]

import pc_cv as C  # noqa: E402


def test_smiles_lists_parses_as_the_keys_child(tmp_path):
    p = tmp_path / "s.csv"
    many = ";".join(f"C{'C' * i}O" for i in range(30))
    p.write_text("molecule_id,smiles\nm1, CCO ;;CCN\nm2," + many + "\nm1,CCC\nm3,CO\n")
    got = C.smiles_lists(p, {"m1", "m2"})
    assert got["m1"] == ["CCO", "CCN"]  # first row of a molecule only, stripped, empties dropped
    assert len(got["m2"]) == 25 and got["m2"][0] == "CO"
    assert "m3" not in got
    q = tmp_path / "bad.csv"
    q.write_text("id,answer\nm1,CCO\n")
    assert C.smiles_lists(q, {"m1"}) == {}


def test_queries_of_test_prepares_peaks_as_training():
    t = pd.DataFrame(dict(
        molecule_id=["a", "a", "b"], ms2_mzs=[[50.0, 100.0, 400.0], [60.0], [70.0, 80.0]],
        ms2_normalized_intensities=[[0.25, 1.0, 1.0], [1.0], [1.0, 0.0]], adduct=["[M+H]+", "[M-H]-", "[M+HCOO]-"],
        ionization_mode=["positive", "negative", "negative"], instrument_type=["timsTOF", "timsTOF", "Orbitrap"],
        precursor_mz=[181.07, 179.06, 225.0], collision_energy_ev=[[20.0, 40.0], [], None]))
    q = C.queries_of_test(t)
    assert len(q["a"]) == 2 and len(q["b"]) == 1
    mz, it, prec, a, mode, instr, ce = q["a"][0]
    assert list(mz) == [50.0, 100.0]  # above precursor + 2 dropped
    assert np.allclose(it, np.array([0.5, 1.0]) / np.sqrt(1.25))  # sqrt, L2
    assert (prec, a, mode, instr, ce) == (181.07, 0, 0, 0, 30.0)
    assert q["a"][1][3:6] == (6, 1, 0) and np.isnan(q["a"][1][6])
    assert q["b"][0][3] == -1 and q["b"][0][5] == 2 and list(q["b"][0][0]) == [70.0]


def test_candidate_cos_takes_the_best_query_and_skips_missing_clouds():
    queries = {"m": [("q0",), ("q1",)], "n": [("q0",)]}
    lists = {"m": ["A", "B", "A", "X"], "n": ["B"]}
    clouds = {"A": "cA", "B": "cB", "X": None}
    table = {("cA", "q0"): 0.2, ("cA", "q1"): 0.7, ("cB", "q0"): 0.4, ("cB", "q1"): 0.1}
    calls = []

    def pred(cl, qs):
        calls.append(len(cl))
        return np.array([table[(c, q[0])] for c, q in zip(cl, qs)])

    got = C.candidate_cos(["m", "n"], lists, queries, clouds, pred)
    assert got == {"m": {"A": 0.7, "B": 0.4}, "n": {"B": 0.4}}
    assert calls == [5]  # one call, duplicates and missing clouds not predicted


def test_key_cos_keeps_the_best_of_a_key_and_skips_none():
    assert C.key_cos(["k1", None, "k1", "k2"], ["a", "b", "c", "d"], {"a": 0.2, "b": 0.9, "c": 0.5}) == {"k1": 0.5}


def rows_for(arm, chain, d_by_w, n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        r = dict(arm=arm, chain=chain, set="np3" if i % 2 else "nk2f", mol=f"m{i}", half=i % 2, base=0.5)
        for w in C.WS:
            r[f"d_{w}"] = d_by_w(w) + 0.001 * rng.normal()
            r[f"move_{w}"] = False
        rows.append(r)
    return rows


def test_summarise_arms_chooses_on_tune_and_reads_hold():
    rows = rows_for("radius", "s531snap", lambda w: 0.02 if w == 2.0 else 0.0)
    rows += rows_for("full", "s531snap", lambda w: 0.0)
    rows += rows_for("radius", "n523snap", lambda w: 0.005)
    rows += rows_for("full", "n523snap", lambda w: 0.0)
    res = C.summarise_arms(pd.DataFrame(rows), ["radius", "full"], ["s531snap", "n523snap"], ["np3", "nk2f"])
    assert res["choice"]["arm"] == "radius" and res["choice"]["w"] == 2.0
    assert res["choice"]["hold"]["s531snap"]["d"] == pytest.approx(0.02, abs=0.002)
    assert res["verdict"] == "adopt for a Public check"
    rows = rows_for("radius", "s531snap", lambda w: 0.02) + rows_for("radius", "n523snap", lambda w: -0.01)
    assert C.summarise_arms(pd.DataFrame(rows), ["radius"], ["s531snap", "n523snap"], ["np3"])["verdict"] == "reject"


def test_pair_share_counts_ties_half():
    rows = [dict(ans_cos=0.5, pairs=[0.4, 0.6, 0.5]), dict(ans_cos=0.1, pairs=[])]
    assert C.pair_share(rows) == dict(pairs=3, share=pytest.approx(0.5))
    assert np.isnan(C.pair_share([])["share"])
