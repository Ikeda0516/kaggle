"""Submissions and EXP_SUMMARY into MLflow, and the hourly sync (12-04).

Written before the code (user 12-04: 「MLFlowで実験管理できていますか。」
→ 「お願いいたします。」). Submissions with their Public scores and the
rows of EXP_SUMMARY.md become MLflow runs; a run already there is updated
in place (tags, metrics) when its row changed, never duplicated. The
hourly script does the whole sync at most once an hour.
"""

import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))

from casmi import track, track_import  # noqa: E402

SUBS = [
    dict(ref="101", date="2026-12-03 18:28:18", status="SubmissionStatus.COMPLETE",
         publicScore="0.431", privateScore="", fileName="submission.csv",
         description="own: p5d1 + H-STACK1 re-rank (own ikeda0516/casmi-own-stack1 v1)"),
    dict(ref="102", date="2026-12-04 00:11:36", status="SubmissionStatus.PENDING",
         publicScore="", privateScore="", fileName="submission.csv",
         description="Notebook X (pub a/b v3, public 0.521)"),
    dict(ref="103", date="2026-12-03 00:11:54", status="SubmissionStatus.COMPLETE",
         publicScore="0.520", privateScore="", fileName="submission.csv",
         description="Notebook CASMI26 0.517 (pub kozykappa/c v6, public 0.520)"),
    dict(ref="104", date="2026-12-04 00:51:26", status="SubmissionStatus.ERROR",
         publicScore="", privateScore="", fileName="submission.csv",
         description="Notebook Spectra EDA | Version 1"),
]


def write_subs(path, rows=SUBS):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


EXP = """# EXP_SUMMARY

| ID | 時刻 | 内容 | 結果 | 判定 |
|---|---|---|---|---|
| EXP-137 | 12-04 02:25 | H-STACK1 (stack) | passes, q00075 | 採用 |
| EXP-138 | 12-04 06:50 | b1n18 | same way: p5d1 +0.0099 |
not a row | EXP-999 | x | y | z |
| EXP-139 | 12-04 07:40 | H-STACKFUSE | S+b - S +0.0003 ||
"""


def test_completed_submissions_become_records(tmp_path):
    got = track_import.submissions(write_subs(tmp_path / "s.csv"))
    by = {r["name"]: r for r in got}
    assert set(by) == {"101", "103", "104"}  # PENDING waits for its score
    assert by["101"]["experiment"] == "submissions"
    assert by["101"]["metrics"] == {"public": 0.431}
    assert by["101"]["tags"]["kind"] == "own"
    assert by["103"]["tags"]["kind"] == "pub"
    assert by["104"]["tags"]["kind"] == "user"
    assert by["104"]["metrics"] == {}
    assert by["101"]["tags"]["description"].startswith("own: p5d1")
    assert by["101"]["time"].startswith("2026-12-03T18:28:18")


def test_a_missing_or_broken_file_gives_nothing(tmp_path):
    assert track_import.submissions(tmp_path / "none.csv") == []
    (tmp_path / "bad.csv").write_text("ref,date\n1\n")
    assert track_import.submissions(tmp_path / "bad.csv") == []


def test_the_rows_of_exp_summary(tmp_path):
    p = tmp_path / "EXP_SUMMARY.md"
    p.write_text(EXP)
    got = track_import.exp_table(p)
    assert [r["name"] for r in got] == ["EXP-137", "EXP-138", "EXP-139"]
    r = got[1]
    assert r["experiment"] == "exp"
    assert r["tags"]["when"] == "12-04 06:50"
    assert r["tags"]["what"] == "b1n18"
    assert r["tags"]["result"] == "same way: p5d1 +0.0099"
    assert r["tags"]["verdict"] == ""
    assert got[0]["tags"]["result"] == "passes, q00075"
    assert got[0]["tags"]["verdict"] == "採用"
    assert got[2]["tags"]["result"] == "S+b - S +0.0003"
    assert r["params"] == {} and r["metrics"] == {}


def test_a_repeated_id_gets_its_own_record(tmp_path):
    p = tmp_path / "EXP_SUMMARY.md"
    p.write_text("| EXP-1 | 12-01 00:00 | a | b | c |\n| EXP-1 | 12-02 00:00 | d | e | f |\n")
    got = track_import.exp_table(p)
    assert [r["name"] for r in got] == ["EXP-1", "EXP-1#2"]
    assert got[0]["id"] != got[1]["id"]


def test_kinds_and_dates():
    assert track_import.kind("own control: lam035 copy") == "own"
    assert track_import.kind("owners notebook") == "user"
    for d in ("2026-12-03 18:28:18", "2026-12-03T18:28:18Z",
              "2026-12-03 18:28:18.553000", "2026-12-04 03:28:18+09:00"):
        rows = [dict(SUBS[0], date=d)]
        import io, tempfile
        with tempfile.TemporaryDirectory() as td:
            r = track_import.submissions(write_subs(Path(td) / "s.csv", rows))[0]
        assert r["tags"]["date"] == "2026-12-03 18:28:18 UTC", d


def test_a_description_with_a_newline(tmp_path):
    rows = [dict(SUBS[0], description="own: line one\nline | two, \"q\"")]
    r = track_import.submissions(write_subs(tmp_path / "s.csv", rows))[0]
    assert r["tags"]["description"] == "own: line one\nline | two, \"q\""


def test_a_long_text_is_cut_but_kept(tmp_path):
    p = tmp_path / "EXP_SUMMARY.md"
    p.write_text(f"| EXP-1 | 12-01 00:00 | w | {'x' * 9000} |\n")
    r = track_import.exp_table(p)[0]
    assert 4000 <= len(r["tags"]["result"]) <= 5000


mlflow = pytest.importorskip("mlflow")


def test_upsert_stores_updates_and_never_duplicates(tmp_path):
    root = tmp_path / "ml"
    p = tmp_path / "EXP_SUMMARY.md"
    p.write_text(EXP)
    assert track_import.upsert(track_import.exp_table(p), root) == (3, 0, 0)
    assert track_import.upsert(track_import.exp_table(p), root) == (0, 0, 3)
    p.write_text(EXP.replace("same way: p5d1 +0.0099", "same way, checked"))
    assert track_import.upsert(track_import.exp_table(p), root) == (0, 1, 2)
    c = mlflow.MlflowClient(track.uri(root))
    e = c.get_experiment_by_name("exp")
    runs = c.search_runs([e.experiment_id])
    assert len(runs) == 3
    r = [x for x in runs if x.info.run_name == "EXP-138"][0]
    assert r.data.tags["result"] == "same way, checked"


def test_a_score_that_arrives_later_is_added(tmp_path):
    root = tmp_path / "ml"
    rows = [dict(SUBS[3])]
    assert track_import.upsert(
        track_import.submissions(write_subs(tmp_path / "a.csv", rows)), root
    ) == (1, 0, 0)
    rows[0].update(status="SubmissionStatus.COMPLETE", publicScore="0.512",
                   privateScore="0.530")
    assert track_import.upsert(
        track_import.submissions(write_subs(tmp_path / "b.csv", rows)), root
    ) == (0, 1, 0)
    c = mlflow.MlflowClient(track.uri(root))
    e = c.get_experiment_by_name("submissions")
    r = c.search_runs([e.experiment_id])[0]
    assert r.data.metrics == {"public": 0.512, "private": 0.53}
    assert r.data.tags["status"] == "SubmissionStatus.COMPLETE"


def test_a_deleted_run_stays_deleted(tmp_path):
    root = tmp_path / "ml"
    p = tmp_path / "EXP_SUMMARY.md"
    p.write_text(EXP)
    track_import.upsert(track_import.exp_table(p), root)
    c = mlflow.MlflowClient(track.uri(root))
    e = c.get_experiment_by_name("exp")
    run = c.search_runs([e.experiment_id])[0]
    c.delete_run(run.info.run_id)
    assert track_import.upsert(track_import.exp_table(p), root)[0] == 0
    from mlflow.entities import ViewType
    assert len(c.search_runs([e.experiment_id], run_view_type=ViewType.ALL)) == 3


def test_one_bad_pending_file_does_not_stop_the_rest(tmp_path):
    import json
    place = tmp_path / "pending"
    good = track.make("g", "smoke", {"a": 1}, {"m": 1.0}, {}, [])
    bad = track.make("b", "smoke", {"a(=,": 1}, {"m": 1.0}, {}, [])
    for r, n in ((bad, "a"), (good, "b")):
        place.mkdir(exist_ok=True)
        (place / f"{n}.json").write_text(json.dumps(r))
    new, known, broken = track.sync(place, tmp_path / "ml")
    assert (new, broken) == (1, 1)


def test_the_writers_lock_excludes_a_second_writer(tmp_path):
    import fcntl
    root = tmp_path / "ml"
    with track.writer(root):
        with open(root / ".write.lock", "w") as f:
            with pytest.raises(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(root / ".write.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_one_failing_source_does_not_stop_the_others(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(track, "ROOT", tmp_path / "ml")
    monkeypatch.setattr(track_import, "ranklab", lambda runs: 1 / 0)
    monkeypatch.setattr(track_import, "take", lambda recs, root: (seen.append(1), (0, 0))[1])
    monkeypatch.setattr(track_import, "upsert", lambda recs, root: (seen.append(2), (0, 0, 0))[1])
    assert track_import.main([str(tmp_path)]) == 1
    assert seen == [1, 1, 2, 2]


class Sub:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_fetch_writes_the_whole_file_or_nothing(tmp_path):
    import fetch_subs

    got = [Sub(ref=7, date="2026-12-04 00:51:26", description="d, with comma",
               status="SubmissionStatus.COMPLETE", public_score="0.5",
               private_score=None, file_name="submission.csv")]
    out = tmp_path / "subs.csv"
    fetch_subs.write(got, out)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert rows[0]["ref"] == "7" and rows[0]["description"] == "d, with comma"
    assert rows[0]["privateScore"] == "" and rows[0]["publicScore"] == "0.5"
    assert not list(tmp_path.glob("*.part"))
    assert track_import.submissions(out)[0]["metrics"] == {"public": 0.5}


def hourly(tmp_path, stamp_age=None):
    """Run tools/mlflow_hourly.sh with stub commands; return the calls."""
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    calls = tmp_path / "calls.txt"
    for name in ("rsync", "python3"):
        f = stub / name
        if not f.exists():  # a test may put its own stub first
            f.write_text(f'#!/bin/bash\necho "{name} $*" >> {calls}\n')
            f.chmod(0o755)
    stamp = tmp_path / "stamp"
    if stamp_age is not None:
        stamp.touch()
        t = time.time() - stamp_age
        os.utime(stamp, (t, t))
    env = dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}",
               MLFLOW_HOURLY_STAMP=str(stamp),
               MLFLOW_HOURLY_LOG=str(tmp_path / "log.txt"),
               MLFLOW_HOURLY_LOCK=str(tmp_path / "lock"),
               MLFLOW_HOURLY_STOPFILE=str(tmp_path / "STOP"),
               MLFLOW_HOURLY_WORK=str(tmp_path / "work"),
               CASMI_REPO=str(REPO))
    subprocess.run(["bash", str(REPO / "tools/mlflow_hourly.sh")], env=env,
                   check=True, timeout=60)
    return calls.read_text().splitlines() if calls.exists() else []


def test_the_hourly_sync_runs_every_step(tmp_path):
    got = hourly(tmp_path)
    assert got[0].startswith("rsync ") and "result.json" in got[0]
    assert any("fetch_subs.py" in c for c in got)
    assert any("casmi.track sync" in c for c in got)
    assert got[-1].startswith("python3 -m casmi.track_import")


def test_the_hourly_sync_waits_an_hour(tmp_path):
    assert hourly(tmp_path, stamp_age=600) == []
    assert hourly(tmp_path, stamp_age=4000) != []


def test_the_stop_file_and_the_lock(tmp_path):
    import fcntl
    (tmp_path / "STOP").touch()
    assert hourly(tmp_path) == []
    (tmp_path / "STOP").unlink()
    with open(tmp_path / "lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert hourly(tmp_path) == []
    assert hourly(tmp_path) != []


def test_a_failing_step_does_not_stop_the_next(tmp_path):
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "rsync").write_text(f"#!/bin/bash\necho \"rsync $*\" >> {tmp_path / 'calls.txt'}\nexit 12\n")
    (stub / "rsync").chmod(0o755)
    got = hourly(tmp_path)
    assert got[-1].startswith("python3 -m casmi.track_import")
    assert "rsync rc=12" in (tmp_path / "log.txt").read_text()
