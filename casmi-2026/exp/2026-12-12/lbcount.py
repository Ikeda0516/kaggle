"""Count the whole leaderboard with the paging API (PLAN.md 12-11 22:56, step 6).
  tools/dock.sh run python exp/2026-12-12/lbcount.py"""
import collections
import datetime as dt
import json
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiGetLeaderboardRequest

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
OUT = Path("/home/yuma/kg/casmi/work/lb")


def main():
    api = KaggleApi()
    api.authenticate()
    rows, token = [], None
    with api.build_kaggle_client() as kg:
        for _ in range(200):
            req = ApiGetLeaderboardRequest()
            req.competition_name = COMP
            api._set_paging(req, 1000, token)
            resp = kg.competitions.competition_api_client.get_leaderboard(req)
            for s in resp.submissions or []:
                rows.append((s.team_id, s.team_name, str(s.submission_date)[:19], float(s.score) if s.score not in (None, "") else None))
            token = resp.next_page_token
            if not token:
                break
            time.sleep(0.3)
    rows = [r for r in rows if r[3] is not None]
    sc = [r[3] for r in rows]
    n = len(sc)
    print("teams", n, "| first", sc[0], "| last", sc[-1])
    gold, silver, bronze = 10 + int(n * 0.002), int(n * 0.05), int(n * 0.10)
    print("medal ranks: gold %d (%.3f), silver %d (%.3f), bronze %d (%.3f)"
          % (gold, sc[gold - 1], silver, sc[silver - 1], bronze, sc[bronze - 1]))
    c = collections.Counter(round(x, 3) for x in sc)
    first = {}
    for i, x in enumerate(sc):
        first.setdefault(round(x, 3), i + 1)
    for v in sorted(c, reverse=True)[:26]:
        print("  %.3f: %4d teams, ranks %d-%d" % (v, c[v], first[v], first[v] + c[v] - 1))
    print("our rank:", [(i + 1, r[3], r[2]) for i, r in enumerate(rows) if "ikeda" in (r[1] or "").lower()][:3])
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"lb_{dt.datetime.now(dt.timezone.utc):%m%d_%H%M}.json"
    f.write_text(json.dumps(rows))
    print("saved", f)


if __name__ == "__main__":
    main()
