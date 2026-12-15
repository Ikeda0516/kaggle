"""exp/2026-12-15/final_result.py: the pure parts (medal lines, rank, what happened to a Public cluster)."""
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "exp" / "2026-12-15"))
import final_result as F  # noqa: E402


def rows(scores):
    return [(i, f"t{i}", "2026-12-14", s) for i, s in enumerate(scores)]


def test_medal_lines():
    assert F.medal_lines(7380) == (24, 369, 738)


def test_medal_name_at_the_lines():
    assert [F.medal(r, 7380) for r in (24, 25, 369, 370, 738, 739)] == ["gold", "silver", "silver", "bronze", "bronze", "none"]


def test_rank_is_the_position_in_the_list():
    assert F.rank_of(rows([0.6, 0.5, 0.4]), 1) == (2, 0.5)
    assert F.rank_of(rows([0.6, 0.5, 0.4]), 9) is None


def test_cluster_private_spread():
    pub = rows([0.536, 0.532, 0.532, 0.532, 0.531])
    priv = [(1, "t1", "", 0.50), (2, "t2", "", 0.50), (0, "t0", "", 0.49), (3, "t3", "", 0.48), (4, "t4", "", 0.47)]
    c = F.cluster(pub, priv, 0.532)
    assert c["teams"] == 3 and c["private_common"][0] == (0.5, 2)
    assert c["ranks"] == (1, 4) and c["median"] == 0.5


def test_private_is_not_out_when_every_score_is_empty():
    assert F.private_out([dict(private=None), dict(private=None)]) is False
    assert F.private_out([dict(private=0.5), dict(private=None)]) is True


def test_number():
    assert F.num("") is None and F.num(None) is None and F.num("0.536") == 0.536


class Err(Exception):
    def __init__(self, code):
        self.response = type("R", (), {"status_code": code})()


def test_retry_waits_on_429_and_gives_the_answer():
    n, slept = [], []

    def f():
        n.append(1)
        if len(n) < 3:
            raise Err(429)
        return "ok"

    assert F.retry(f, waits=(1, 2, 3), sleep=slept.append) == "ok" and slept == [1, 2]


def test_retry_does_not_hide_a_real_error():
    import pytest

    def f():
        raise Err(403)

    with pytest.raises(Err):
        F.retry(f, waits=(1,), sleep=lambda w: None)
