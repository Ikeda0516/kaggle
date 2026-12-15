import importlib.util
from pathlib import Path

s = importlib.util.spec_from_file_location("an_box", Path(__file__).resolve().parents[1] / "exp/2026-12-12/an_box.py")
B = importlib.util.module_from_spec(s)
s.loader.exec_module(B)


def test_move_forms():
    k = [f"k{i}" for i in range(7)]
    v = [0.0] * 6 + [9.0]
    assert B.move(k, v, "K", 1.0)[:2] == ["k0", "k6"] and sorted(B.move(k, v, "K", 1.0)) == k
    assert B.move(k, v, "T", 0.4)[:5] == k[:5]  # position 7 is outside the top five, its low z moves nothing inside
    u = [0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
    assert B.move(k, u, "T", 0.4)[0] == "k2" and B.move(k, u, "T", 0.4)[5:] == k[5:]
    assert B.move(k, None, "K", 1.0) == k and B.move(k, v, "K", 0) == k and B.move(k, v[:5], "K", 1.0) == k


def test_pairs():
    r = B.pairs([("np3", "m", "g", "x")], {("np3", "m"): ["a", "x", "b"]}, {("np3", "m"): [0.0, 1.0, 2.0]})
    assert r == dict(above=1.0, n_above=1, below=0.0, n_below=1)


def test_grid_starts_at_the_cautious_end():
    assert B.GRID[0] == ("K", 0.1) and len(B.GRID) == 11
