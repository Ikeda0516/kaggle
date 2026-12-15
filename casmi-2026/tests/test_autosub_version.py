"""tools/autosub version choice (12-07): /pub submits the version that holds the Code tab's number, never a guess.

- sanpier/casmi26-lb-0-531-neural-rank-1-swap: the current v2 had no run status; `competitions submit -v 2` was refused ("Did not find
  provided Notebook Output File") in the 19:12 and 21:10 windows, while v1 (0.531) was right; the user submitted it from the browser.
- dennis6886/casmi26-parent-spectrum-reranking (12-01): listed at 0.515 (= v5); /pub submitted the newest finished v7, which scored 0.497.
- mizeroluckygall/casmi26-e160-0-526-nb12-analog-channel: the best v5 (0.527) had no finished run; the newest finished v4 scored 0.138.
- The run the Code tab lists is the newest finished version (60 notebooks checked 12-07). The version with the best score is in the
  notebook's public view model (kernels.LegacyKernelsService/GetKernelViewModel: bestSubmissionScore)."""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import autosub as A

NOW = datetime(2026, 12, 7, 14, 0, tzinfo=timezone.utc)


def item(v, run_id, status=None, created="2026-12-07T04:16:00.000Z"):
    run = {"id": run_id, "kernelId": 1, "dateCreated": created}
    if status:
        run["status"] = status
    return {"version": {"id": 1000 + v, "versionNumber": v}, "run": run}


def vm(best_v=None, best_score=None, ref="a/b", run=None, shown_run=None, shown_score=None):
    j = {}
    if best_v is not None or best_score is not None:
        j["bestSubmissionScore"] = {
            "scoreFormatted": best_score,
            "kernelVersionNumber": best_v,
            "kernelSessionUrl": f"/code/{ref}?scriptVersionId={run}",
        }
    if shown_run is not None:
        j["submission"] = {"id": 9, "sourceScriptVersionId": shown_run, "scoreFormatted": shown_score}
    return j


def views(default, per_version=None):
    """view(ref, version=None): the default view, or the view of one version (its own submission)"""
    calls = []

    def view(ref, version=None):
        calls.append(version)
        if version is None:
            return default
        return (per_version or {}).get(version, {})

    view.calls = calls
    return view


def choose(k, items, view, current=lambda ref: 99, now=NOW):
    logs, alerts = [], []
    hist = items if callable(items) else (lambda ref, kid: items)
    got = A.choose_version(k, hist, current, logs.append, view=view, alert=alerts.append, now=now)
    return got, logs, alerts


SANPIER = [item(2, 379316491), item(1, 379153727, "COMPLETE")]
PARENT = [item(v, 100 + v, "COMPLETE") for v in range(2, 8)] + [item(1, 101, "CANCEL_ACKNOWLEDGED")]
MIZERO = [item(5, 105), item(4, 104, "COMPLETE", "2026-09-16T20:16:00Z"), item(3, 103, "ERROR"), item(1, 101, "COMPLETE")]


# ---- pick_version (the listed run) ----
def test_pick_version_listed_run_and_newest():
    assert A.pick_version(SANPIER, 379153727) == 1
    assert A.pick_version(SANPIER, "379153727") == 1  # ids compared as text
    assert A.pick_version([item(3, 30, "COMPLETE"), item(2, 20, "COMPLETE")], 20) == 2
    assert A.pick_version([item(3, 30, "ERROR"), item(2, 20, "COMPLETE")], 30) is None
    assert A.pick_version([item(9, 90, "CANCEL_ACKNOWLEDGED"), item(2, 20, "COMPLETE"), item(5, 50, "COMPLETE")]) == 5
    assert A.pick_version([]) is None


def test_pick_version_ignores_odd_items():
    odd = [{"version": {"versionNumber": "x"}, "run": {"status": "COMPLETE", "id": 1}}, {"version": {}}, {"run": {"status": "COMPLETE"}},
           {}, {"version": {"versionNumber": 0}, "run": {"status": "COMPLETE", "id": 2}}]
    assert A.pick_version(odd) is None
    assert A.pick_version(odd + [item(4, 40, "COMPLETE")]) == 4


# ---- reading the view model ----
def test_best_version_parsing():
    assert A.best_version(vm(11, "0.517")) == (11, 0.517)
    assert A.best_version({}) == (None, None)
    assert A.best_version(vm("3", "-")) == (3, None)
    assert A.best_version(vm(3, "nan")) == (3, None)  # not finite
    assert A.best_version(vm(3, "")) == (3, None)
    assert A.best_version(vm(0, "0.5")) == (None, 0.5)
    assert A.best_version(vm("x", "0.5270")) == (None, 0.527)


def test_session_url():
    assert A.session_run(vm(5, "0.515", ref="dennis6886/p", run=105)) == ("/code/dennis6886/p", "105")
    assert A.session_run({}) == (None, None)


# ---- choose_version ----
def test_the_version_with_the_best_score_is_chosen_not_the_newest():  # dennis6886 parent-spectrum
    k = {"ref": "dennis6886/p", "kid": 1, "run": 107, "score": 0.515}
    got, logs, alerts = choose(k, PARENT, views(vm(5, "0.515", ref="dennis6886/p", run=105)))
    assert got == (5, True) and not alerts


def test_sanpier():
    k = {"ref": "sanpier/x", "kid": 2, "run": 379153727, "score": 0.531}
    got, _, alerts = choose(k, SANPIER, views(vm(1, "0.531", ref="sanpier/x", run=379153727)))
    assert got == (1, True) and not alerts


def test_a_best_score_below_the_code_tab_skips_and_the_tolerance_is_for_rounding():
    k = {"ref": "a/b", "kid": 1, "run": 107, "score": 0.531}
    got, logs, alerts = choose(k, PARENT, views(vm(5, "0.517", run=105)))
    assert got == (None, False) and any("below" in m for m in logs) and not alerts
    k2 = dict(k, score=0.527)
    assert choose(k2, PARENT, views(vm(5, "0.5265", run=105)))[0] == (5, True)  # 4 decimals, rounds to the listed 0.527
    assert choose(dict(k, score=0.514), PARENT, views(vm(5, "0.515", run=105)))[0] == (5, True)  # the listing lags: fine


def test_an_unfinished_best_with_a_finished_tie_takes_the_finished_one():
    k = {"ref": "a/b", "kid": 1, "run": 104, "score": 0.527}
    view = views(vm(5, "0.527", run=105), {4: vm(shown_run=104, shown_score="0.527")})
    got, logs, _ = choose(k, MIZERO, view)
    assert got == (4, True)


def test_an_unfinished_best_without_a_tie_is_tried_unverified_while_young_then_skipped():  # mizeroluckygall
    k = {"ref": "a/b", "kid": 1, "run": 104, "score": 0.527}
    view = views(vm(5, "0.527", run=105), {4: vm(shown_run=104, shown_score="0.138"), 1: vm(shown_run=101, shown_score="0.120")})
    got, logs, _ = choose(k, MIZERO, view)
    assert got == (5, False)  # never v4 (0.138)
    later = datetime(2026, 12, 8, 6, 0, tzinfo=timezone.utc)  # > 24 h after the run was created
    got, logs, _ = choose(k, MIZERO, view, now=later)
    assert got == (None, False) and any("stale" in m for m in logs)


def test_the_tie_search_is_capped():
    many = [item(v, 100 + v, "COMPLETE") for v in range(1, 40)] + [item(40, 140)]
    view = views(vm(40, "0.527", run=140))
    choose({"ref": "a/b", "kid": 1, "run": 139, "score": 0.527}, many, view)
    assert len([c for c in view.calls if c is not None]) <= A.TIE_LOOKUPS


def test_a_final_or_missing_best_run_skips():
    k = {"ref": "a/b", "kid": 1, "run": 104, "score": 0.527}
    for items in ([item(5, 105, "ERROR"), item(4, 104, "COMPLETE")], [item(5, 105, "CANCEL_ACKNOWLEDGED"), item(4, 104, "COMPLETE")],
                  [item(4, 104, "COMPLETE")]):
        got, logs, _ = choose(k, items, views(vm(5, "0.527", run=105)))
        assert got == (None, False), items


def test_a_failed_history_uses_the_best_unverified():
    def boom(ref, kid):
        raise RuntimeError("history down")

    got, _, _ = choose({"ref": "a/b", "kid": 1, "run": 104, "score": 0.527}, boom, views(vm(5, "0.527", run=105)))
    assert got == (5, False)


def test_another_notebook_or_another_run_is_refused_with_an_alert():
    k = {"ref": "a/b", "kid": 1, "run": 107, "score": 0.515}
    got, _, alerts = choose(k, PARENT, views(vm(5, "0.515", ref="c/d", run=105)))
    assert got == (None, False) and alerts
    got, _, alerts = choose(k, PARENT, views(vm(5, "0.515", run=999)))  # the url's run is not v5's run in the history
    assert got == (None, False) and alerts


def test_no_best_in_the_view_skips_with_an_alert_unless_the_shown_version_earned_the_number():
    k = {"ref": "a/b", "kid": 1, "run": 107, "score": 0.515}
    got, _, alerts = choose(k, PARENT, views({}))
    assert got == (None, False) and alerts  # never the newest finished version on a guess
    got, _, alerts = choose(k, PARENT, views(vm(shown_run=107, shown_score="0.515")))
    assert got == (7, True) and not alerts  # the shown (= listed) version itself holds the number
    got, _, alerts = choose(k, PARENT, views(vm(shown_run=107, shown_score="0.497")))
    assert got == (None, False) and alerts


def test_a_failed_view_skips_with_an_alert():
    def boom(ref, version=None):
        raise RuntimeError("view down")

    got, logs, alerts = choose({"ref": "a/b", "kid": 1, "run": 107, "score": 0.515}, PARENT, boom)
    assert got == (None, False) and alerts


def test_the_title_source_keeps_the_current_version():
    got, _, _ = choose({"ref": "a/b", "score": 0.5}, PARENT, views(vm(5, "0.5")), current=lambda ref: 7)
    assert got == (7, False)


def test_a_no_output_refusal_is_remembered_only_for_a_version_seen_finished():
    assert A.remember_refusal("no output file", verified=True)
    assert not A.remember_refusal("no output file", verified=False)
    assert A.remember_refusal("non-versioned datasets", verified=False)
    assert not A.remember_refusal("", verified=True)


def test_pub_alert_writes_once_a_day(tmp_path):
    a = tmp_path / "ALERT"
    A.pub_alert("view down", "view", root=tmp_path, now=NOW)
    A.pub_alert("view down again", "view", root=tmp_path, now=NOW)
    A.pub_alert("other", "other", root=tmp_path, now=NOW)
    lines = a.read_text().splitlines()
    assert len(lines) == 2 and "view down" in lines[0] and "other" in lines[1]
