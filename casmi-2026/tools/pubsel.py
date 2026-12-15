"""The decisions of the CASMI /pub (tools/autosub.py), without network (11-16, user: 「何としてでも、casmi版のコマンドpubを行えるように
実装してください。」). The same rules as NTL's /pub (NTL tools/autosub.py):
  - my best Public = the best COMPLETE submission; a public notebook of mine still being scored counts at its Code-tab score;
  - candidates = public notebooks whose Code-tab Public >= best + margin (scores above 1 are bogus: MRR is at most 1), not mine, not
    submitted yet (a submission whose url is the notebook or my copy, or whose message says "pub <ref>", pending or at least as good);
  - the day's slots = 5 per UTC day minus every submission of the day (the user's hand submissions included) minus keep.
Submissions are plain dicts here: url, description, status, public_score (None / "" while pending), date (datetime, UTC).
Tests: tests/test_pubsel.py."""

import datetime as dt, re

DAILY = 5


def _score(s):
    v = s.get("public_score")
    return None if v in (None, "") else float(v)


def _num(v):
    return (
        isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v
    )  # 11-16 (review): a listing value that is not a number is no candidate


def best_public(subs):
    return max(
        [
            _score(s)
            for s in subs
            if str(s.get("status", "")).endswith("COMPLETE")
            and _score(s) is not None
        ]
        or [0.0]
    )


def _mine(s, ref, me):
    slug = ref.split("/")[1]
    txt = f"{s.get('url') or ''} {s.get('description') or ''}"
    # 11-16 (review): "pub a/x" must not match "pub a/x2"
    return (
        f"/code/{ref}?" in txt
        or f"/code/{me}/{slug}?" in txt
        or re.search(rf"pub {re.escape(ref)}[ ,)]", txt) is not None
    )


def submitted_version(ref, version, subs):
    """11-16 (review): a version of a notebook I submitted once is never submitted again, whatever it scored (bestPublicScore is the best
    over the versions; the current version can score lower, which made the old rule submit it again in every window)"""
    return any(
        re.search(
            rf"pub {re.escape(ref)} v{int(version)}[ ,)]",
            s.get("description") or "",
        )
        for s in subs
    )


def submitted(ref, score, subs, me):
    for s in subs:
        if _mine(s, ref, me):
            v = _score(s)
            if v is None or score is None or v >= score - 1e-9:
                return True
    return False


def pending(ref, subs, me):
    return any(
        _mine(s, ref, me)
        and _score(s) is None
        and not any(x in str(s.get("status", "")) for x in ("ERROR", "FAILED"))
        for s in subs
    )


def slots_left(subs, today, keep=0):
    used = sum(1 for s in subs if s.get("date") and s["date"].date() == today)
    return max(0, DAILY - used - keep), used


def submitted_on(ref, subs, me, day):
    """12-04 (review of the 2-hour windows): I submitted this notebook on this UTC day."""
    return any(_mine(s, ref, me) and s.get("date") and s["date"].date() == day for s in subs)


def candidates(ks, subs, me, margin=0.001, today=None):
    """ks: [{ref, title, score}] in the Code tab's score order. Returns (best, threshold, candidates).
    today (a UTC date): at most one submission of a notebook per UTC day (12-04: with 12 windows a day, a notebook whose new versions
    keep scoring below its Code tab number would otherwise take every slot)."""
    best = best_public(subs)
    pend = [
        k["score"]
        for k in ks
        if _num(k["score"]) and k["score"] <= 1 and pending(k["ref"], subs, me)
    ]
    if pend and max(pend) > best:
        best = max(pend)
    thr = round(best + margin, 6)
    c = [
        k
        for k in ks
        if _num(k["score"])
        and thr <= k["score"] <= 1
        and not k["ref"].startswith(me + "/")
        and not submitted(k["ref"], k["score"], subs, me)
        and not (today is not None and submitted_on(k["ref"], subs, me, today))
    ]
    return best, thr, c


TITLE_SCORE = __import__("re").compile(r"(?<![\d.])(0\.\d{3,4})(?![\d.])")


def title_score(title):
    """11-16: the score an author writes in a notebook title ("CASMI26 0.492 | ...", "casmi26-0.489"): the largest 0.xxx in it, else None.
    Used only when the Code tab's numbers are not available (the official API lists notebooks in score order without numbers)."""
    v = [float(x) for x in TITLE_SCORE.findall(title or "")]
    return max(v) if v else None


def utc_today():
    return dt.datetime.now(dt.timezone.utc).date()
