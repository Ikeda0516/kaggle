"""List EVERY public notebook of the competition (not only the top ones).

usage: python exp/2026-11-29/census_list.py OUT.json
Two sources: the API's list (every page, five orders) and the Code tab's
list (bestPublicScore). Nothing is downloaded or executed.
"""

import json
import sys
import time

import requests

sys.path.insert(0, "tools")
import autosub  # noqa: E402

COMP, COMP_ID = autosub.COMP, autosub.COMP_ID
ORDERS = ("dateCreated", "dateRun", "scoreDescending", "voteCount", "hotness")


def api_list(found):
    """Add the notebooks of the public API, every page of every order."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    for order in ORDERS:
        n0, page = len(found), 0
        while page < 60:
            page += 1
            for k in range(4):
                try:
                    got = api.kernels_list(
                        competition=COMP,
                        sort_by=order,
                        page=page,
                        page_size=100,
                    )
                    break
                except Exception as e:  # noqa: BLE001
                    print(order, page, repr(e)[:120], flush=True)
                    time.sleep(10 * (k + 1))
                    got = []
            for x in got or []:
                r = found.setdefault(x.ref, dict(ref=x.ref))
                r.update(
                    title=x.title,
                    votes=getattr(x, "total_votes", None),
                    run=str(getattr(x, "last_run_time", "")),
                )
            if len(got or []) < 100:
                break
            time.sleep(0.7)
        print(order, "pages", page, "new", len(found) - n0, flush=True)


def tab_list(found):
    """Add the Code tab's list (scores)."""
    for order in ("SCORE_DESCENDING", "DATE_CREATED", "VOTE_COUNT"):
        s = requests.Session()
        s.headers.update(
            {"User-Agent": autosub.UA, "Accept-Language": "en-US,en;q=0.9"}
        )
        url = f"https://www.kaggle.com/competitions/{COMP}/code"
        s.get(url, timeout=60)
        for page in range(1, 80):
            body = {
                "kernelFilterCriteria": {
                    "search": "",
                    "listRequest": {
                        "competitionId": COMP_ID,
                        "sortBy": order,
                        "pageSize": 100,
                        "group": "EVERYONE",
                        "page": page,
                    },
                },
                "detailFilterCriteria": {
                    "deletedAccessBehavior": "RETURN_NOTHING",
                    "unauthorizedAccessBehavior": "RETURN_NOTHING",
                    "excludeResultsFilesOutputs": True,
                    "wantOutputFiles": False,
                    "kernelIds": [],
                    "outputFileTypes": [],
                    "includeInvalidDataSources": False,
                },
                "readMask": "pinnedKernels",
            }
            r = s.post(
                "https://www.kaggle.com/api/i/kernels.KernelsService/"
                "ListKernels",
                json=body,
                timeout=60,
                headers={
                    "x-xsrf-token": s.cookies.get("XSRF-TOKEN") or "",
                    "content-type": "application/json",
                    "accept": "application/json",
                    "origin": "https://www.kaggle.com",
                    "referer": url,
                },
            )
            if r.status_code != 200:
                print(order, page, "status", r.status_code, flush=True)
                break
            got = r.json().get("kernels", [])
            for k in got:
                ref = k["scriptUrl"].removeprefix("/code/")
                x = found.setdefault(ref, dict(ref=ref, title=k["title"]))
                x["score"] = k.get("bestPublicScore")
                x["created"] = k.get("dateCreated") or k.get("dateRun")
                x["fork"] = (k.get("forkParent") or {}).get("scriptUrl")
            if len(got) < 100:
                break
            time.sleep(0.8)
        print(order, "pages", page, "total", len(found), flush=True)


def main():
    """Run both and write the list."""
    found = {}
    api_list(found)
    try:
        tab_list(found)
    except Exception as e:  # noqa: BLE001
        print("code tab", repr(e)[:200], flush=True)
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(sorted(found.values(), key=lambda r: r["ref"]), f, indent=0)
    n = sum(1 for r in found.values() if r.get("score") is not None)
    print("notebooks", len(found), "with a score", n)


if __name__ == "__main__":
    main()
