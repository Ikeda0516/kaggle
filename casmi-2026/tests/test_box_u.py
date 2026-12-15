"""Tests for exp/2026-12-11/box_u.py and u_judge.py (H-NO7U, PLAN.md 12-11): sets whose libraries keep the answers' spectra."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "exp/2026-12-11"), str(ROOT / "src")]
import box_u  # noqa: E402
import u_judge  # noqa: E402


def test_register_adds_an_unfiltered_set():
    sets, hours = {"np3": ("ans_np3", {"lib": "_np3"})}, {}
    box_u.register("np3u", "ans_np3", sets, hours)
    assert sets["np3u"] == ("ans_np3", {}) and hours["np3u"] == box_u.HOURS
    assert sets["np3"] == ("ans_np3", {"lib": "_np3"})  # the filtered set is untouched


def test_register_refuses_filtered_names():
    with pytest.raises(SystemExit):
        box_u.register("np3", "ans_np3", {"np3": ("ans_np3", {"lib": "_np3"})}, {})
    with pytest.raises(SystemExit):
        box_u.register("np3x", "ans_np3", {}, {})  # the name must end with "u"


def test_clean_ids_drop_multiplex():
    ans = {"a": "K1", "b": "K2", "c": "K3"}
    assert u_judge.clean_ids(ans, {"b": True, "c": False}) == ["a", "c"]
    assert u_judge.clean_ids(ans, {}) == ["a", "b", "c"]


def test_first_moves():
    la = {"a": ["K1", "X"], "b": ["Y", "K2"], "c": []}
    lb = {"a": ["X", "K1"], "b": ["Y", "K2"], "c": ["Z"]}
    ans = {"a": "K1", "b": "K2", "c": "K3"}
    r = u_judge.first_moves(la, lb, ans, ["a", "b", "c"])
    assert r == dict(changed=2, a_right=1, b_right=0)
