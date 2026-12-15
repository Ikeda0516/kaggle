import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-11-23"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fuse as F


def test_fuse_agreement_wins_and_dedup_by_key():
    a = ["CCO", "CCN", "CCC"]
    b = ["CCN", "CCO", "CCCl"]
    r = F.fuse(a, b, k=10)
    assert (
        set(r[:2]) == {"CCO", "CCN"} and r[0] == "CCO"
    )  # tie broken by A's order
    assert len(r) == len(set(r)) == 4
    assert (
        F.fuse(a, ["OCC"], k=10)[0] == "CCO"
        and len(F.fuse(a, ["OCC"], k=10)) == 3
    )  # same molecule written differently counts once


def test_fuse_caps_at_25():
    a = [f"C{'C' * i}O" for i in range(25)]
    b = [f"C{'C' * i}N" for i in range(25)]
    assert len(F.fuse(a, b)) == 25
