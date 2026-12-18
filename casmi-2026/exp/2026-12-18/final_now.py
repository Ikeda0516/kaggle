"""12-18: the confirmed Private board (after Kaggle's checks): our rank, the team count and the medal lines. Report only, nothing is submitted.
  python exp/2026-12-18/final_now.py [out.json]   (needs the kaggle package and an API key)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-15"))
import final_result as F  # noqa: E402


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    subs = F.retry(lambda: api.competition_submissions(F.COMP, page_size=200))
    team = subs[0].team_name
    priv, pub = F.board(api, False), F.board(api, True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(dict(priv=priv, pub=pub)))
    n = len(priv)
    g, s, b = F.medal_lines(n)
    print(f"Private board: {n} teams | gold {g} ({priv[g - 1][3]:.3f}) silver {s} ({priv[s - 1][3]:.3f}) bronze {b} ({priv[b - 1][3]:.3f})")
    for t in {r[0] for r in priv if r[1] == team}:
        q, p = F.rank_of(priv, t), F.rank_of(pub, t)
        print("our team: Public", p, "-> Private", q, "| medal:", F.medal(q[0], n))
    for x in subs:
        if x.ref in F.PICKS:
            v = float(x.private_score)
            print("  pick", x.ref, x.public_score, "->", v, f"(about rank {sum(r[3] > v for r in priv) + 1})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
