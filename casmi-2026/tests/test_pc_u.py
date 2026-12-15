"""Tests for exp/2026-12-11/pc_u.py (H-PCU, PLAN.md 12-11): the point-cloud rerank read on an unfiltered set."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "exp/2026-12-11")]
import pc_u  # noqa: E402


def test_read_u_drops_multiplex_and_other_rows():
    rows = pd.DataFrame([
        dict(arm="pciso_ctl", set="np3u", chain="s531neon", mol="a", **{"d_2.0": 0.5, "move_2.0": True}),
        dict(arm="pciso_ctl", set="np3u", chain="s531neon", mol="b", **{"d_2.0": -0.5, "move_2.0": True}),
        dict(arm="pciso_ctl", set="np3u", chain="s531neon", mol="c", **{"d_2.0": 0.0, "move_2.0": False}),
        dict(arm="pciso_ctl", set="np3u", chain="s531neon", mol="m", **{"d_2.0": 1.0, "move_2.0": True}),  # MULTIPLEX
        dict(arm="pciso_ctl", set="np3u", chain="other", mol="a", **{"d_2.0": 9.0, "move_2.0": True}),
    ])
    r = pc_u.read_u(rows, "s531neon", "pciso_ctl", 2.0, {"m": True})
    assert r["n"] == 3 and r["d"] == pytest.approx(0.0) and r["up"] == 1 and r["down"] == 1 and r["first_moves"] == 2
    assert r["se"] == pytest.approx(pd.Series([0.5, -0.5, 0.0]).std(ddof=1) / 3 ** 0.5)


def test_verdict():
    assert pc_u.verdict(dict(d=-0.001, se=0.002))
    assert not pc_u.verdict(dict(d=-0.003, se=0.002))
