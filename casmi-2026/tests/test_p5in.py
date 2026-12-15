import importlib.util
from pathlib import Path

s = importlib.util.spec_from_file_location("p5in", Path(__file__).resolve().parents[1] / "exp/2026-12-12/p5in.py")
P = importlib.util.module_from_spec(s)
s.loader.exec_module(P)


def test_inside_moves_only_the_given_slots():
    k = ["a", "p", "b", "q", "r", "c"]
    v = [9, 0.0, 9, 0.0, 5.0, 9]
    new = P.inside(k, [1, 3, 4], v, 2.0)
    assert new == ["a", "r", "b", "p", "q", "c"]
    assert P.inside(k, [1, 3, 4], v, 0.0) == k and P.inside(k, [1], v, 2.0) == k and P.inside(k, [1, 3], None, 2.0) == k
    assert P.inside(k, [1, 3, 4], [9, None, 9, 1.0, 2.0, 9], 9.0)[4] in ("p", "q")
