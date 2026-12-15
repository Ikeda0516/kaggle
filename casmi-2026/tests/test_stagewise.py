"""12-09 EXP-195: exp/2026-12-09/stagewise.py (per-stage changes of the answers' ranks)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-09")]

import stagewise as S  # noqa: E402


def test_rr_vec():
    ans = {"m1": "A", "m2": "B", "m3": "C"}
    r = S.rr_vec({"m1": ["A", "X"], "m2": ["X", "B"]}, ans, ["m1", "m2", "m3"])
    assert r.tolist() == [1.0, 0.5, 0.0]
    assert S.rr_vec({"m1": ["X"] * 25 + ["A"]}, {"m1": "A"}, ["m1"]).tolist() == [0.0]  # rank 26 does not count


def test_stage_rows_counts_moves():
    ans = {"m1": "A", "m2": "B"}
    stages = [("c1", {"m1": ["A", "X"], "m2": ["X", "B"]}),
              ("c2", {"m1": ["X", "A"], "m2": ["X", "B"]}),  # an insertion pushes m1's answer to rank 2
              ("c3", {"m1": ["X", "A"], "m2": ["B", "X"]})]
    rows = S.stage_rows(stages, ans)
    assert rows[0] == dict(stage="c1", mrr=0.75, top1=1, in25=2)
    assert rows[1]["d"] == pytest.approx(-0.25) and rows[1]["down"] == 1 and rows[1]["up"] == 0
    assert rows[1]["top1_lost"] == 1 and rows[1]["top1_won"] == 0
    assert rows[2]["top1_won"] == 1 and rows[2]["up"] == 1 and rows[2]["mrr"] == pytest.approx(0.75)
