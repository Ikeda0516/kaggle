"""12-08 H-EV250: exp/2026-12-08/box_ev.py adds the class-1 set to its own copy of casmi.allnb only."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "exp/2026-12-08")]

import box_ev  # noqa: E402
from casmi import allnb  # noqa: E402


def test_register_adds_the_set_without_filtered_copies():
    allnb.SETS.pop("ev250", None)
    allnb.HOURS.pop("ev250", None)
    box_ev.register()
    assert allnb.SETS["ev250"] == ("ans_ev250", {})
    assert allnb.HOURS["ev250"] == 6
    assert "ev250" not in allnb.ALL  # the screening's lanes never take it


def test_register_keeps_an_existing_entry():
    allnb.SETS["ev250"] = ("other", {"x": "_y"})
    box_ev.register()
    assert allnb.SETS["ev250"] == ("other", {"x": "_y"})
    allnb.SETS.pop("ev250", None)
    allnb.HOURS.pop("ev250", None)
