"""12-15 after the deadline: our Private rank right now (first 1,000 rows only, one call), while late submissions are still being scored.
  tools/dock.sh run python exp/2026-12-15/rank_now.py   -> one line; appends to logs/rank_now.log"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_result as F  # noqa: E402

TEAM = 16899192  # our team id on the board (final_priv.json, 12-15 09:00)


def summary(rows, team_id, n_teams):
    g, s, b = F.medal_lines(n_teams)
    hit = next(((i + 1, r[3]) for i, r in enumerate(rows) if r[0] == team_id), None)
    if not hit:
        return dict(rank=None, score=None, bronze=b, margin=None, medal="?", n=n_teams)
    return dict(rank=hit[0], score=hit[1], bronze=b, margin=b - hit[0], medal=F.medal(hit[0], n_teams), n=n_teams)


def first_page(api, public, size=200, pages=5):
    """The API gives 200 rows a page: 5 pages reach rank 1,000 (enough for the bronze line, 742)."""
    from kagglesdk.competitions.types.competition_api_service import ApiGetLeaderboardRequest
    rows, token = [], None
    with api.build_kaggle_client() as kg:
        for _ in range(pages):
            q = ApiGetLeaderboardRequest()
            q.competition_name = F.COMP
            q.override_public = public
            api._set_paging(q, size, token)
            r = F.retry(lambda: kg.competitions.competition_api_client.get_leaderboard(q))
            rows += [(s.team_id, s.team_name, str(s.submission_date)[:19], float(s.score)) for s in r.submissions or [] if F.num(s.score) is not None]
            token = r.next_page_token
            if not token:
                break
            time.sleep(1.0)
    return rows


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 7425  # team count from the last whole board
    rows = first_page(api, False)
    print("rows on the first page", len(rows), flush=True)
    s = summary(rows, TEAM, n)
    line = f"{time.strftime('%m-%d %H:%M')} Private rank {s['rank']} ({s['score']}) | bronze line {s['bronze']} of {n} | margin {s['margin']} | {s['medal']}"
    print(line)
    log = Path(__file__).resolve().parents[2] / "logs" / "rank_now.log"
    with log.open("a") as f:
        f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
