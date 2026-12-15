"""tools/pubsel.py: the CASMI /pub decisions (11-16)."""

import sys, datetime as dt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pubsel as P

ME = "ikeda0516"
T = dt.date(2026, 11, 16)


def sub(
    url="", desc="", status="SubmissionStatus.COMPLETE", score=None, day=T
):
    return dict(
        url=url,
        description=desc,
        status=status,
        public_score=score,
        date=dt.datetime(
            day.year, day.month, day.day, 3, tzinfo=dt.timezone.utc
        ),
    )


def test_best_and_candidates():
    subs = [
        sub("/code/a/x?scriptVersionId=1", score="0.492"),
        sub(
            "/code/b/y?scriptVersionId=2",
            score="0.488",
            day=dt.date(2026, 11, 14),
        ),
    ]
    ks = [
        dict(ref="c/z", title="z", score=0.510),
        dict(ref="a/x", title="x", score=0.492),
        dict(ref="d/w", title="w", score=0.4925),
        dict(ref=ME + "/mine", title="m", score=0.6),
        dict(ref="e/bogus", title="b", score=1645.5),
        dict(ref="f/none", title="n", score=None),
    ]
    best, thr, c = P.candidates(ks, subs, ME)
    assert best == 0.492 and thr == 0.493 and [k["ref"] for k in c] == ["c/z"]


def test_already_submitted_and_copies():
    subs = [
        sub("/code/ikeda0516/z?scriptVersionId=9", score="0.510")
    ]  # my copy of c/z reached its score
    assert P.submitted("c/z", 0.510, subs, ME)
    assert not P.submitted(
        "c/z", 0.515, subs, ME
    )  # the author has a better version now
    assert P.submitted(
        "c/z",
        0.515,
        [
            sub(
                desc="Notebook Z (pub c/z, public 0.515)",
                status="SubmissionStatus.PENDING",
            )
        ],
        ME,
    )


def test_a_pending_public_notebook_counts_at_its_score():
    subs = [
        sub("/code/a/x?scriptVersionId=1", score="0.492"),
        sub("/code/c/z?scriptVersionId=3", status="SubmissionStatus.PENDING"),
    ]
    ks = [
        dict(ref="c/z", title="z", score=0.510),
        dict(ref="g/copy", title="copy of z", score=0.510),
    ]
    best, thr, c = P.candidates(ks, subs, ME)
    assert best == 0.510 and c == []  # the copy with the same score waits


def test_slots_count_the_users_hand_submissions():
    subs = [sub(), sub(), sub(day=dt.date(2026, 11, 15))]
    assert P.slots_left(subs, T) == (3, 2) and P.slots_left(
        subs, T, keep=1
    ) == (2, 2)
    assert P.slots_left([sub() for _ in range(6)], T) == (0, 6)


def test_title_scores():
    assert (
        P.title_score("CASMI26 0.492 | Network Rerank + Learned Reranker")
        == 0.492
    )
    assert (
        P.title_score("casmi26-0.489") == 0.489
        and P.title_score("CASMI26 LB 0.488 | Peaks to Structures + Network")
        == 0.488
    )
    assert (
        P.title_score("CASMI26 Apex 500 SOTA Dual Neural Dual Mode V5") is None
        and P.title_score("casmi26-0488-repro-v1") is None
    )
    assert (
        P.title_score("v1.0.2 notes 0.5011 beats 0.492") == 0.5011
        and P.title_score(None) is None
    )


def test_prefix_refs_and_versions():
    subs = [sub(desc="Notebook X2 (pub a/x2, public 0.500)")]
    assert not P.submitted("a/x", 0.5, subs, ME) and P.submitted(
        "a/x2", 0.5, subs, ME
    )
    subs = [
        sub(desc="Notebook X (pub a/x v7, public 0.495)", score="0.480")
    ]  # scored below its listing: still never again
    assert (
        P.submitted_version("a/x", 7, subs)
        and not P.submitted_version("a/x", 8, subs)
        and not P.submitted_version("a/x7", 7, subs)
    )


def test_non_numbers_in_the_listing_are_ignored():
    ks = [
        dict(ref="c/z", title="z", score="0.6"),
        dict(ref="d/w", title="w", score=True),
        dict(ref="e/v", title="v", score=0.51),
    ]
    assert [k["ref"] for k in P.candidates(ks, [], ME)[2]] == ["e/v"]


def test_one_submission_per_notebook_per_utc_day():
    # 12-04 review of the 2-hour windows: a notebook whose new versions keep
    # scoring below its Code tab number must not take every slot of a day
    subs = [
        sub("/code/a/x?scriptVersionId=1", score="0.521"),
        sub("/code/n/hot?scriptVersionId=4", score="0.519"),
    ]
    ks = [dict(ref="n/hot", title="hot", score=0.525),
          dict(ref="b/y", title="y", score=0.523)]
    best, thr, c = P.candidates(ks, subs, ME, today=T)
    assert [k["ref"] for k in c] == ["b/y"]
    # the next UTC day it may go again
    best, thr, c = P.candidates(ks, subs, ME, today=T + dt.timedelta(days=1))
    assert [k["ref"] for k in c] == ["n/hot", "b/y"]
    # without a day (old callers) nothing changes
    assert [k["ref"] for k in P.candidates(ks, subs, ME)[2]] == ["n/hot", "b/y"]
