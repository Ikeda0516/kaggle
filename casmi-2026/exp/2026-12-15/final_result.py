"""12-15 (after the deadline, 08:59 JST): our Private scores and the final leaderboard. Report only, nothing is submitted.

  tools/dock.sh run python exp/2026-12-15/final_result.py
Prints "PRIVATE NOT OUT" (exit 3) while Kaggle has not published the Private scores. Saves work/lb/final_{pub,priv,subs}.json."""
import collections
import json
import statistics
import sys
import time
from pathlib import Path

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
OUT = Path("/home/yuma/kg/casmi/work/lb")
PICKS = (59779401, 59828241)


def num(x):
    return None if x in (None, "") else float(x)


def medal_lines(n):
    return 10 + int(n * 0.002), int(n * 0.05), int(n * 0.10)


def medal(rank, n):
    g, s, b = medal_lines(n)
    return "gold" if rank <= g else "silver" if rank <= s else "bronze" if rank <= b else "none"


def rank_of(rows, team_id):
    return next(((i + 1, r[3]) for i, r in enumerate(rows) if r[0] == team_id), None)


def private_out(subs):
    return any(s["private"] is not None for s in subs)


def cluster(pub, priv, score):
    ids = {r[0] for r in pub if round(r[3], 3) == score}
    got = [(i + 1, r[3]) for i, r in enumerate(priv) if r[0] in ids]
    if not got:
        return dict(teams=len(ids), private_common=[], ranks=None, median=None)
    c = collections.Counter(round(s, 3) for _, s in got)
    return dict(teams=len(ids), private_common=c.most_common(5), ranks=(got[0][0], got[-1][0]), median=statistics.median(s for _, s in got))


def retry(f, waits=(20, 40, 60, 90, 120, 180), sleep=time.sleep):
    """Kaggle answers 429 after one whole board (seen 12-14 23:15): wait and ask again for the same page."""
    for w in (*waits, None):
        try:
            return f()
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            if w is None or (code is not None and code not in (429, 500, 502, 503, 504)):
                raise
            print(f"retry in {w} s: {type(e).__name__} {code}", flush=True)
            sleep(w)


def board(api, public):
    from kagglesdk.competitions.types.competition_api_service import ApiGetLeaderboardRequest
    rows, token = [], None
    with api.build_kaggle_client() as kg:
        for _ in range(200):
            q = ApiGetLeaderboardRequest()
            q.competition_name = COMP
            q.override_public = public
            api._set_paging(q, 1000, token)
            r = retry(lambda: kg.competitions.competition_api_client.get_leaderboard(q))
            rows += [(s.team_id, s.team_name, str(s.submission_date)[:19], float(s.score)) for s in r.submissions or [] if num(s.score) is not None]
            token = r.next_page_token
            if not token:
                break
            time.sleep(1.0)
    return rows


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    raw = retry(lambda: api.competition_submissions(COMP, page_size=200))
    subs = [dict(ref=x.ref, date=str(x.date)[:19], public=num(x.public_score), private=num(x.private_score), team=x.team_name, name=(x.url or "").split("/")[-1].split("?")[0], desc=(x.description or "")[:90]) for x in raw]
    print("our submissions", len(subs), "| with a Private score", sum(s["private"] is not None for s in subs))
    if not private_out(subs):
        print("PRIVATE NOT OUT")
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    pub, priv = board(api, True), board(api, False)
    for n, v in (("pub", pub), ("priv", priv), ("subs", subs)):
        (OUT / f"final_{n}.json").write_text(json.dumps(v))
    if [r[3] for r in pub[:200]] == [r[3] for r in priv[:200]]:
        print("WARNING: the two boards are the same -> the Private board is not out yet, only our own scores are")
    n = len(priv)
    g, s, b = medal_lines(n)
    print(f"Private board: {n} teams | gold {g} ({priv[g - 1][3]:.3f}) silver {s} ({priv[s - 1][3]:.3f}) bronze {b} ({priv[b - 1][3]:.3f})")
    ids = {r[0] for r in pub + priv if r[1] == subs[0]["team"]}
    for t in ids:
        p, q = rank_of(pub, t), rank_of(priv, t)
        print("our team: Public", p, "-> Private", q, "| medal:", medal(q[0], n) if q else "?")
    for v in (0.535, 0.532, 0.531, 0.524):
        print(f"Public {v} cluster:", cluster(pub, priv, v))
    print("final picks:")
    for x in subs:
        if x["ref"] in PICKS:
            print("  ", x["ref"], x["public"], "->", x["private"], x["name"])
    print("our best by Private:")
    for x in sorted((x for x in subs if x["private"] is not None), key=lambda x: -x["private"])[:12]:
        place = sum(r[3] > x["private"] for r in priv) + 1
        print("  ", x["ref"], x["public"], "->", x["private"], f"(about rank {place})", x["name"] or x["desc"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
