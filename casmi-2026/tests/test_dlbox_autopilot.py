"""11-28 tools/dlbox_autopilot.py: the DL-BoxII autopilot for the days the local PC is away (workers kept alive, its own backlog fed,
disk guard, Kaggle /pub and an own-submission queue only while the local feeder is silent)."""

import importlib.util, json, os, time
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]


@pytest.fixture
def A(tmp_path, monkeypatch):
    for d in (
        "jobq/pending",
        "jobq/gside",
        "jobq/done",
        "jobq/failed",
        "logs",
        "oof",
        "tools",
    ):
        (tmp_path / d).mkdir(parents=True)
    monkeypatch.setenv("CASMI_REPO", str(tmp_path))
    spec = importlib.util.spec_from_file_location(
        "ap", R / "tools/dlbox_autopilot.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    calls = []

    def fake(cmd, timeout=60, env=None):
        calls.append(cmd if isinstance(cmd, str) else " ".join(cmd))

        class P:
            returncode = 1 if "has-session" in calls[-1] else 0
            stdout = ""
            stderr = ""

        return P()

    monkeypatch.setattr(m, "run", fake)
    monkeypatch.setattr(m, "free_gb", lambda p: 500.0)
    return m, tmp_path, calls


def test_missing_workers_are_restarted_but_not_while_stopped(A):
    m, root, calls = A
    m.ensure_workers()
    new = [c for c in calls if "new-session" in c]
    assert (
        len(new) == 6
        and any("worker.sh dlbox 0" in c for c in new)
        and any("gside.sh dlbox 2" in c for c in new)
    )
    calls.clear()
    (root / "jobq/GSIDE_STOP").touch()
    m.ensure_workers()
    assert len([c for c in calls if "new-session" in c]) == 3
    calls.clear()
    (root / "jobq/STOP").touch()
    m.ensure_workers()
    assert not [c for c in calls if "new-session" in c]


def test_the_backlog_is_fed_once_in_order_up_to_the_target(A):
    m, root, calls = A
    (root / "jobq/backlog_auto.tsv").write_text(
        "# comment\nr1\tbash a.sh x\nbad name\tbash b.sh\nr2\tbash c.sh\t7200\nr3\tbash d.sh\n"
    )
    (root / "jobq/pending/0261_local.sh").write_text("x")
    m.feed(target=3)
    p = sorted(f.name for f in (root / "jobq/pending").glob("*.sh"))
    assert p == ["0261_local.sh", "x0001_r1.sh", "x0002_r2.sh"]
    t = (root / "jobq/pending/x0002_r2.sh").read_text()
    assert (
        "# machine: dlbox" in t
        and "# timeout: 7200" in t
        and t.rstrip().endswith("bash c.sh")
    )
    m.feed(target=3)
    assert (
        len(list((root / "jobq/pending").glob("*.sh"))) == 3
    )  # full: nothing more
    for f in (root / "jobq/pending").glob("x*.sh"):
        f.rename(root / "jobq/done" / f.name)
    m.feed(target=3)
    assert sorted(f.name for f in (root / "jobq/pending").glob("x*.sh")) == [
        "x0003_r3.sh"
    ]
    m.feed(target=3)
    assert sorted(f.name for f in (root / "jobq/pending").glob("x*.sh")) == [
        "x0003_r3.sh"
    ]  # each line once


def test_the_disk_guard_stops_feeding(A, monkeypatch):
    m, root, calls = A
    (root / "jobq/backlog_auto.tsv").write_text("r1\tbash a.sh\n")
    monkeypatch.setattr(m, "free_gb", lambda p: 20.0)
    assert (
        m.main([]) == 0
        and not list((root / "jobq/pending").glob("*.sh"))
        and "disk" in (root / "logs/AUTO_ALERT").read_text()
    )


def test_side_jobs_go_one_at_a_time_with_their_headers(A):
    m, root, calls = A
    (root / "jobq/backlog_auto_side.tsv").write_text(
        "s1\t8\t3\tbash x.sh\ns2\t30\t3\tbash y.sh\ns3\t6\t2\tbash z.sh\n"
    )
    m.feed_side()
    g = list((root / "jobq/gside").glob("*.sh"))
    assert len(g) == 1
    t = g[0].read_text()
    assert (
        "# gpu-mem-gb: 8" in t and "# timeout: 10800" in t and "bash x.sh" in t
    )
    m.feed_side()
    assert (
        len(list((root / "jobq/gside").glob("*.sh"))) == 1
    )  # waits for the queue to empty
    g[0].unlink()
    m.feed_side()
    n = [f.name for f in (root / "jobq/gside").glob("*.sh")]
    assert len(n) == 1 and n[0].endswith(
        "_s3.sh"
    )  # s2 asks for more than 20 GB: skipped


def test_kaggle_acts_only_while_the_local_feeder_is_silent(A):
    m, root, calls = A
    (root / "jobq/.local_alive").touch()
    assert m.local_alive()
    old = time.time() - 7200
    os.utime(root / "jobq/.local_alive", (old, old))
    assert not m.local_alive()
    (root / "jobq/.local_alive").unlink()
    assert not m.local_alive()


def test_pub_window_keys():
    spec = importlib.util.spec_from_file_location(
        "ap2", R / "tools/dlbox_autopilot.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    import datetime as dt

    # 12-04 (user: 2 hours instead of 12): 12 windows from 09:10 JST
    want = {
        (1, 9, 10): "20261201_w00", (1, 11, 9): "20261201_w00",
        (1, 11, 10): "20261201_w01", (1, 22, 0): "20261201_w06",
        (2, 3, 0): "20261201_w08", (2, 8, 59): "20261201_w11",
        (2, 9, 5): None, (2, 9, 0): None, (2, 9, 10): "20261202_w00",
        (1, 23, 10): "20261201_w07", (2, 0, 9): "20261201_w07",
        # review: the PC runs at a window's start; DL-BoxII waits 15 min so
        # the two never race (the PC's mark is fresh by then)
        (1, 11, 24): "20261201_w01",
    }
    for (d, h, mi), key in want.items():
        assert m.pub_key(dt.datetime(2026, 12, d, h, mi)) == key, (d, h, mi)
    for h, mi in ((9, 10), (11, 10), (11, 23), (23, 10), (7, 24)):
        assert m.pub_key(dt.datetime(2026, 12, 2, h, mi), late=15) is None
    assert m.pub_key(dt.datetime(2026, 12, 2, 7, 25), late=15) == "20261201_w11"


HDR = "ref,fileName,date,description,status,publicScore,privateScore\n"


def listing(*rows):
    return HDR + "".join(
        f'{i},submission.csv,{d},"{desc}",SubmissionStatus.COMPLETE,0.5,\n'
        for i, (d, desc) in enumerate(rows)
    )


def subs_calls(calls):
    return [c for c in calls if "competitions submit" in c]


def test_own_queue_submits_with_a_marker_once_and_proves_it_by_the_listing(
    A, monkeypatch
):
    m, root, calls = A
    today = m.utc_today()
    state = {"rows": [(f"{today} 01:00:00", "by hand, with a comma")]}
    monkeypatch.setattr(m, "submissions_csv", lambda: listing(*state["rows"]))
    out = {"rc": 0, "out": "Successfully submitted to Enveda"}
    monkeypatch.setattr(
        m,
        "submit",
        lambda args: (calls.append(" ".join(args)), (out["rc"], out["out"]))[
            1
        ],
    )
    (root / "jobq/kaggle_queue.tsv").write_text(
        "# slug\tversion\tnot_before\tmessage\nme/a\t1\t2026-11-01\tfirst (own me/zz v9)\nme/a\t1\t2026-11-01\tdup line\n"
        "me/b\t2\t2099-01-01\tlater\nme/c\t3\t2026-11-01\tthird\n"
    )
    m.own_queue(per_day=2, keep=1)
    s1 = subs_calls(calls)
    assert (
        len(s1) == 1
        and "-k me/a -v 1" in s1[0]
        and "-m (own me/a v1) first own me/zz v9" in s1[0]
    )  # marker first, no fake marker
    calls.clear()
    m.own_queue(per_day=2, keep=1)
    assert not subs_calls(calls)  # sent, not yet listed: nothing else goes
    state["rows"].append((f"{today} 02:00:00", "(own me/a v1) first"))
    calls.clear()
    m.own_queue(per_day=2, keep=1)
    s2 = subs_calls(calls)
    assert (
        len(s2) == 1 and "-k me/c -v 3" in s2[0]
    )  # a proven, the dup line skipped, b not due
    assert "SUBMITTED" in (root / "jobq/kaggle_state.tsv").read_text()


def test_a_refused_submit_is_retried_after_2_hours_at_most_3_times(
    A, monkeypatch
):
    m, root, calls = A
    monkeypatch.setattr(m, "submissions_csv", lambda: listing())
    monkeypatch.setattr(
        m,
        "submit",
        lambda args: (calls.append(" ".join(args)), (1, "400 Bad Request"))[1],
    )
    (root / "jobq/kaggle_queue.tsv").write_text("me/a\t1\t2026-11-01\tfirst\n")
    t = [1000.0]
    monkeypatch.setattr(m.time, "time", lambda: t[0])
    for k in range(8):
        m.own_queue(per_day=2, keep=1)
        t[0] += 3600
    assert (
        len(subs_calls(calls)) == 3
        and "FAILED" in (root / "logs/AUTO_ALERT").read_text()
    )


def test_a_sent_but_never_listed_submit_is_not_resent(A, monkeypatch):
    m, root, calls = A
    monkeypatch.setattr(m, "submissions_csv", lambda: listing())
    monkeypatch.setattr(
        m,
        "submit",
        lambda args: (
            calls.append(" ".join(args)),
            (0, "Successfully submitted"),
        )[1],
    )
    (root / "jobq/kaggle_queue.tsv").write_text(
        "me/a\t1\t2026-11-01\tfirst\nme/c\t3\t2026-11-01\tthird\n"
    )
    t = [1000.0]
    monkeypatch.setattr(m.time, "time", lambda: t[0])
    for k in range(6):
        m.own_queue(per_day=2, keep=1)
        t[0] += 3600
    s = subs_calls(calls)
    assert (
        len(s) == 2 and "me/a" in s[0] and "me/c" in s[1]
    )  # a is never resent; c goes after the 3 h wait
    assert "not listed" in (root / "logs/AUTO_ALERT").read_text()


def test_the_listing_must_be_sane_before_any_submit(A, monkeypatch):
    m, root, calls = A
    (root / "jobq/kaggle_queue.tsv").write_text("me/a\t1\t2026-11-01\tfirst\n")
    for bad in (
        None,
        "ref,fileName,status\n1,s.csv,COMPLETE\n",
        HDR + "1,s.csv,yesterday,x,COMPLETE,0.5,\n",
    ):
        monkeypatch.setattr(m, "submissions_csv", lambda b=bad: b)
        m.own_queue(per_day=2, keep=1)
    assert not subs_calls(calls)
    today = m.utc_today()
    monkeypatch.setattr(
        m,
        "submissions_csv",
        lambda: listing(*[(f"{today} 0{i}:00:00", "x") for i in range(4)]),
    )
    m.own_queue(per_day=2, keep=1)
    assert not subs_calls(calls)  # 4 used + 1 kept for /pub


def test_bad_queue_dates_are_refused(A, monkeypatch):
    m, root, calls = A
    monkeypatch.setattr(m, "submissions_csv", lambda: listing())
    (root / "jobq/kaggle_queue.tsv").write_text(
        "me/a\t1\t12-03\tfirst\nME/x\t1\t2026-11-01\tbad slug\nme/b\tv2\t2026-11-01\tbad version\n"
    )
    m.own_queue(per_day=2, keep=1)
    assert (
        not subs_calls(calls)
        and "bad queue line" in (root / "logs/AUTO_ALERT").read_text()
    )


def test_a_failing_step_does_not_stop_the_others(A, monkeypatch):
    m, root, calls = A
    monkeypatch.setattr(m, "feed", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(m, "local_alive", lambda: True)
    assert (
        m.main([]) == 0
        and (root / "logs/autopilot_last").exists()
        and "feed" in (root / "logs/AUTO_ALERT").read_text()
    )


def test_fast_failures_pause_the_feeding(A):
    m, root, calls = A
    (root / "jobq/backlog_auto.tsv").write_text(
        "r1\tbash a.sh\nr2\tbash b.sh\n"
    )
    for i in range(3):
        (root / f"jobq/failed/x000{i}_bad.sh").write_text("x")
    m.feed(target=3)
    assert (
        not list((root / "jobq/pending").glob("*.sh"))
        and (root / "jobq/AUTO_FEED_PAUSED").exists()
    )


def test_local_alive_ignores_a_future_mtime(A):
    m, root, calls = A
    (root / "jobq/.local_alive").touch()
    fut = time.time() + 7200
    os.utime(root / "jobq/.local_alive", (fut, fut))
    assert not m.local_alive()


def test_auto_stop(A):
    m, root, calls = A
    (root / "jobq/backlog_auto.tsv").write_text("r1\tbash a.sh\n")
    (root / "jobq/AUTO_STOP").touch()
    assert (
        m.main([]) == 0
        and not calls
        and not list((root / "jobq/pending").glob("*.sh"))
    )
