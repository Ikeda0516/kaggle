import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-14"))
import fullcmp as F  # noqa: E402


def test_mismatch():
    a = {1: list("abcdef"), 2: list("abc"), 3: [], 4: list("abcdeX")}
    b = {1: list("bacdef"), 2: list("abc"), 3: ["z"], 4: list("abcdeY")}
    r = F.mismatch(a, b, [1, 2, 3, 4])
    assert r["n"] == 4 and r["first"] == 2 and r["first_share"] == 0.5
    assert r["top5_set_share"] == 0.25 and r["top5_order_share"] == 0.5


def test_right_alone():
    a = {1: ["x"], 2: ["y"], 3: ["q"], 4: []}
    b = {1: ["x"], 2: ["n"], 3: ["r"], 4: ["w"]}
    assert F.right_alone(a, b, {1: "x", 2: "y", 3: "z", 4: "w"}, [1, 2, 3, 4]) == dict(a_only=1, b_only=1, both=1)


def test_wanted():
    names = ("np2b2f", "np3", "ev250x", "ev250xx")
    assert F.wanted(names, None) == list(names)
    assert F.wanted(names, ["np3", "ev250"]) == ["np3", "ev250x", "ev250xx"]
