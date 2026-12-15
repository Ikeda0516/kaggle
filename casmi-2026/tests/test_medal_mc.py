"""exp/2026-11-16/medal_mc.py (11-16): the Monte Carlo behind "how likely is it to miss a medal" -- the medal lines, the grouping of tied
teams into shared solutions, and the rank of our entry under ties."""

import sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "exp" / "2026-11-16"))
import medal_mc as M


def test_cutoffs_follow_the_kaggle_table():
    assert M.cutoffs(5386) == (20, 269, 538)
    assert (
        M.cutoffs(1000) == (12, 50, 100)
        and M.cutoffs(999) == (11, 50, 100)
        and M.cutoffs(250) == (10, 50, 100)
    )
    assert M.cutoffs(249) == (10, 49, 99) and M.cutoffs(99) == (9, 19, 39)
    assert [M.medal(r, 5386) for r in (1, 20, 21, 269, 270, 538, 539)] == [
        "gold",
        "gold",
        "silver",
        "silver",
        "bronze",
        "bronze",
        "none",
    ]


def test_big_buckets_become_shared_solutions_small_ones_stay_single():
    s = np.array([0.55, 0.50, 0.50] + [0.49] * 6 + [0.48])
    sol = M.solutions(s, gmin=5, split=1, rng=np.random.default_rng(0))
    assert (
        len(set(sol[3:9])) == 1 and len(set(sol)) == 5
    )  # the six 0.49 share one, the two 0.50 do not
    sol3 = M.solutions(s, gmin=5, split=3, rng=np.random.default_rng(0))
    assert len(set(sol3[3:9])) == 3 and len(set(sol3)) == 7


def test_without_noise_the_rank_is_the_leaderboard_rank_and_ties_follow_the_order():
    s = np.concatenate(
        [
            np.linspace(0.60, 0.51, 30),
            np.full(200, 0.50),
            np.linspace(0.49, 0.30, 1770),
        ]
    )  # 2000 teams: bronze line 200, silver 100
    sol = M.solutions(s, gmin=10, split=1, rng=np.random.default_rng(0))
    kw = dict(u_pub=0.0, draws=50, seed=1)
    early = M.simulate(s, 40, sol, tie="order", **kw)
    late = M.simulate(s, 225, sol, tie="order", **kw)
    assert (
        early["rank_median"] == 41
        and early["bronze"] == 0
        and early["silver"] == 1.0
        and early["none"] == 0
    )
    assert (
        late["rank_median"] == 226 and late["none"] == 1.0
    )  # same score, but behind the line inside the tie
    rnd = M.simulate(s, 225, sol, tie="random", u_pub=0.0, draws=4000, seed=1)
    assert (
        0.08 < rnd["none"] < 0.22 and 0.25 < rnd["silver"] < 0.45
    )  # uniform place in the tie: 30 of 200 fall behind rank 200


def test_a_real_gain_over_the_tied_cluster_jumps_all_of_it():
    s = np.concatenate(
        [
            np.linspace(0.60, 0.51, 30),
            np.full(200, 0.50),
            np.linspace(0.49, 0.30, 1770),
        ]
    )
    sol = M.solutions(s, gmin=10, split=1, rng=np.random.default_rng(0))
    r = M.simulate(
        s,
        225,
        sol,
        tie="order",
        u_pub=0.0,
        draws=200,
        seed=1,
        gain=0.005,
        gain_sd=0.0,
    )
    assert r["rank_median"] == 31 and r["silver"] == 1.0
    r = M.simulate(
        s,
        225,
        sol,
        tie="order",
        u_pub=0.0,
        draws=200,
        seed=1,
        gain=-0.005,
        gain_sd=0.0,
    )  # a loss costs nothing: the copy is the 2nd final
    assert r["rank_median"] == 226


def test_growth_moves_the_lines_and_fills_the_cluster_behind_us():
    s = np.concatenate(
        [
            np.linspace(0.60, 0.51, 30),
            np.full(200, 0.50),
            np.linspace(0.49, 0.30, 1770),
        ]
    )
    sol = M.solutions(s, gmin=10, split=1, rng=np.random.default_rng(0))
    r = M.simulate(
        s,
        225,
        sol,
        tie="order",
        u_pub=0.0,
        draws=50,
        seed=1,
        growth=1.5,
        join=1.0,
    )  # 3000 teams: bronze line 300; newcomers tie behind us
    assert r["rank_median"] == 226 and r["bronze"] == 1.0
    r = M.simulate(
        s,
        225,
        sol,
        tie="order",
        u_pub=0.0,
        draws=50,
        seed=1,
        growth=1.5,
        join=0.0,
        above_x=4.0,
    )  # 90 new solutions like the top 30 -> most land above
    assert r["rank_median"] > 226


def test_noise_changes_the_order_between_solutions():
    s = np.concatenate(
        [
            np.linspace(0.60, 0.51, 30),
            np.full(200, 0.50),
            np.linspace(0.49, 0.30, 1770),
        ]
    )
    sol = M.solutions(s, gmin=10, split=1, rng=np.random.default_rng(0))
    r = M.simulate(s, 40, sol, tie="order", u_pub=0.01, draws=3000, seed=1)
    assert (
        0 < r["none"] < 1
        and abs(r["gold"] + r["silver"] + r["bronze"] + r["none"] - 1) < 1e-9
    )
