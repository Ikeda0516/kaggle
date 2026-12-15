"""Tests for exp/2026-12-09/e180x.py (H-E180X)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp" / "2026-12-09"))
import e180x as X  # noqa: E402


def test_move_to_end_keeps_both_orders():
    assert X.move_to_end(["a", "b", "c", "d"], {"b", "a"}) == ["c", "d", "a", "b"]
    assert X.move_to_end(["a", "b"], set()) == ["a", "b"]


def test_rr_top25():
    keys = [f"k{i}" for i in range(30)]
    assert X.rr(keys, "k0") == 1.0
    assert X.rr(keys, "k3") == 0.25
    assert X.rr(keys, "k27") == 0.0  # beyond 25
    assert X.rr(keys, "zz") == 0.0


def test_flag_set_only_e180_and_not_np():
    libs = {"A": {"enveda-180"}, "B": {"enveda-180", "gnps"}, "C": {"enveda-180"}, "D": {"massbank"}}
    assert X.flag_set(libs, np_keys={"C"}) == {"A"}
