import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp" / "2026-12-15"))
import rank_now as R  # noqa: E402


def rows(scores):
    return [(i, f"t{i}", "2026-12-14 10:00:00", s) for i, s in enumerate(scores)]


def test_summary_finds_us_and_margin():
    b = rows([0.5, 0.4, 0.38, 0.375, 0.374, 0.37])
    s = R.summary(b, team_id=3, n_teams=40)
    assert s["rank"] == 4 and s["score"] == 0.375
    assert s["bronze"] == 4 and s["margin"] == 0 and s["medal"] == "gold"  # 10 + 0.2 % keeps the first 10 gold


def test_summary_missing_team():
    s = R.summary(rows([0.5, 0.4]), team_id=99, n_teams=7425)
    assert s["rank"] is None and s["medal"] == "?"


def test_summary_out_of_medal():
    s = R.summary(rows([0.5] * 800), team_id=799, n_teams=7425)
    assert s["bronze"] == 742 and s["margin"] == -58 and s["medal"] == "none"
