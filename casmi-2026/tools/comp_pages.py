"""Keep the competition's overview and rules pages up to date (11-12, user chat 11-12 21:18: 「overview と rulesは最新のものにしてください。
常駐コンテナで、.pyで1日一回最新のものにするのがいいと思います。」).

Fetches every page of the competition through the Kaggle API (`competition_list_pages`, the same source as the 10-18 copies) and writes:
  competition/overview/<name>.md   Description, Evaluation, Timeline, Prizes, Code Requirements, abstract, and any new page
  competition/rules/<name>.md      rules, foundational-rules
  competition/data/data-description.md
  competition/overview/pages.json  all pages as fetched (name, content)
A page whose content changed keeps its old text and a unified diff in competition/history/<YYYYMMDD_HHMM>_<name>.{old.md,diff}; one line per
change goes to competition/CHANGES.md (shown by tools/session_status.sh; the 12:13 analysis reads it). A page that disappeared is kept on disk
and noted as removed.
Daily: exp/day1025/night_ensure.sh (container ntl-runtime) calls it every 2 min with --daily; it runs once a day from 12:05 JST (before the
12:13 analysis), never 07:45-09:15; marker competition/.pages_fetched (the date). Read-only towards Kaggle. Never prints credentials.
Tests: tests/test_comp_pages.py.
usage: python tools/comp_pages.py [--daily] [--comp name-that-llm]
"""

import argparse, difflib, json, os, sys, time
from datetime import datetime

R = "/mnt/c/Users/xlq/large/kg/casmi"
C = "competition"


def path_of(name, c=C):
    if name in ("rules", "foundational-rules"):
        return f"{c}/rules/{name}.md"
    if name == "data-description":
        return f"{c}/data/data-description.md"
    return f"{c}/overview/{name}.md"


def due(mark, today, hm):
    """Once a day from 12:05, never in the fill window 07:45-09:15."""
    if os.path.exists(mark) and open(mark).read().strip() == today:
        return False
    return hm >= 1205 and not (745 <= hm < 915)


def apply_pages(got, c, when, stamp):
    """Write the fetched pages under c; returns the change lines (also appended to c/CHANGES.md)."""
    changes = []
    os.makedirs(f"{c}/history", exist_ok=True)
    os.makedirs(f"{c}/overview", exist_ok=True)
    for p in got:
        f = path_of(p["name"], c)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        old = open(f, encoding="utf-8").read() if os.path.exists(f) else None
        if old == p["content"]:
            continue
        if old is not None:
            safe = p["name"].replace(" ", "_").replace("/", "_")
            open(
                f"{c}/history/{stamp}_{safe}.old.md", "w", encoding="utf-8"
            ).write(old)
            d = list(
                difflib.unified_diff(
                    old.splitlines(),
                    p["content"].splitlines(),
                    f"{p['name']} (before)",
                    f"{p['name']} ({when})",
                    lineterm="",
                )
            )
            open(
                f"{c}/history/{stamp}_{safe}.diff", "w", encoding="utf-8"
            ).write("\n".join(d) + "\n")
            add = sum(
                1 for l in d if l.startswith("+") and not l.startswith("+++")
            )
            rem = sum(
                1 for l in d if l.startswith("-") and not l.startswith("---")
            )
            changes.append(
                f"- {when} **{p['name']}** changed (+{add} / -{rem} lines): {f}, diff {c}/history/{stamp}_{safe}.diff"
            )
        else:
            changes.append(f"- {when} **{p['name']}** new page: {f}")
        open(f, "w", encoding="utf-8").write(p["content"])
    names = {p["name"] for p in got}
    pj = f"{c}/overview/pages.json"
    prev = (
        [x["name"] for x in json.load(open(pj, encoding="utf-8"))]
        if os.path.exists(pj)
        else []
    )
    changes += [
        f"- {when} **{n}** no longer returned by the API (kept on disk: {path_of(n, c)})"
        for n in prev
        if n not in names
    ]
    json.dump(
        got, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1
    )
    if changes:
        new = not os.path.exists(f"{c}/CHANGES.md")
        with open(f"{c}/CHANGES.md", "a", encoding="utf-8") as fh:
            if new:
                fh.write(
                    "# competition/ のページの変化（tools/comp_pages.py、1 日 1 回）\n\n"
                )
            fh.write("\n".join(changes) + "\n")
    return changes


def fetch(comp):
    import warnings

    warnings.filterwarnings("ignore")
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    for k in range(3):
        try:
            return [
                {"name": p.name, "content": p.content or ""}
                for p in api.competition_list_pages(comp)
            ]
        except Exception as e:
            print(
                f"{datetime.now():%m-%d %H:%M:%S} fetch failed ({type(e).__name__}: {str(e)[:120]}), retry {k + 1}"
            )
            time.sleep(30)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", action="store_true")
    ap.add_argument(
        "--comp", default="enveda-CASMI26-molecule-id-mass-spectra"
    )
    a = ap.parse_args()
    os.chdir(R)
    mark = f"{C}/.pages_fetched"
    now = datetime.now()
    if a.daily and not due(
        mark, now.strftime("%Y%m%d"), int(now.strftime("%H%M"))
    ):
        return
    got = fetch(a.comp)
    if not got:
        print("no pages returned; nothing written")
        sys.exit(1)
    ch = apply_pages(
        got, C, now.strftime("%m-%d %H:%M"), now.strftime("%Y%m%d_%H%M")
    )
    open(mark, "w").write(now.strftime("%Y%m%d"))
    print(
        f"{now:%m-%d %H:%M} {len(got)} pages fetched, {len(ch)} changed: "
        + ("; ".join(c.split("**")[1] for c in ch) or "none")
    )


if __name__ == "__main__":
    main()
