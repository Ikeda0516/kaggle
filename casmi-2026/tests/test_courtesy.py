"""RankLab waits while the chain's GPU stages run (11-29)."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from casmi.lab import courtesy, worker  # noqa: E402  (src layout)

ICE = "/var/tmp/casmi_base/env/bin/python /kaggle/input/x/ice_runner.py /k"
GL = "/var/tmp/casmi_base/env/bin/python /kaggle/input/x/gl_runner.py /k"
N1 = "/var/tmp/casmi_base/env/bin/python /kaggle/working/glb_driver.py"
PC = "/var/tmp/casmi_base/env/bin/python /kaggle/working/pc_runner.py /k"
MAIN = "/var/tmp/casmi_base/env/bin/python /kaggle/working/p2s_code/runner.py"
LAB = "/home/u/.venv/bin/python -m casmi.lab.worker /in /runs 8"


class Clock:
    """A clock that only sleeping moves."""

    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s


def make(commands, **kw):
    """Return (courtesy, clock); commands(clock) gives {pid: line}."""
    c = Clock()
    cmds = {}

    def apps(gpu):
        got = commands(c)
        cmds.clear()
        if got is None:
            return None
        cmds.update(got if isinstance(got, dict) else enumerate(got))
        return list(cmds)

    kw = dict(command=cmds.get, start=lambda p: 7) | kw
    return courtesy.Courtesy(
        "1", apps=apps, clock=c.time, sleep=c.sleep, **kw
    ), c


@pytest.mark.parametrize(
    "lines,want",
    [
        ([ICE], True),
        ([LAB, GL], True),
        ([PC, N1], True),
        ([LAB, LAB, PC], False),
        ([MAIN, LAB], False),
        ([], False),
        ([None], False),
        (["python /x/not_ice_runner.py"], False),
        (["bash ice_runner.py.txt"], False),
    ],
)
def test_only_the_gpu_stages_of_the_chain_count(lines, want):
    assert bool(make(lambda c: lines)[0].stages()) is want


@pytest.mark.parametrize("gpu", [None, "", "0,1", "GPU-abc", "1;ls"])
def test_without_one_plain_gpu_number_nothing_waits(gpu):
    def apps(g):
        raise AssertionError("asked")

    assert courtesy.Courtesy(gpu, apps=apps).stages() is None


def test_unreadable_readings_never_hold_the_worker():
    def apps(g):
        raise OSError("no nvidia-smi")

    assert courtesy.Courtesy("1", apps=apps).stages() is None

    def slow(g):
        raise subprocess.TimeoutExpired("nvidia-smi", 20)

    assert courtesy.Courtesy("1", apps=slow).stages() is None


def test_it_waits_until_the_stage_ends_and_keeps_beating():
    k, c = make(lambda c: [ICE] if c.now < 300 else [PC])
    beats = []
    assert k.wait(lambda: beats.append(c.now), lambda: False) >= 300
    assert 300 <= c.now <= 360
    assert len(beats) >= 10
    assert max(b - a for a, b in zip(beats, beats[1:], strict=False)) <= 60


def test_it_stops_waiting_within_seconds_when_the_worker_must_stop():
    k, c = make(lambda c: [ICE])
    k.wait(lambda: None, lambda: c.now >= 90)
    assert c.now <= 92


def test_a_hung_stage_is_waited_for_only_once():
    state = {"on": True}
    k, c = make(lambda c: {5: ICE} if state["on"] else {}, longest=1000)
    k.wait(lambda: None, lambda: False)
    assert 1000 <= c.now <= 1100
    for _ in range(5):
        c.now += 60
        assert k.wait(lambda: None, lambda: False) == 0
    state["on"] = False
    c.now += 60
    k.wait(lambda: None, lambda: False)  # it ended: the next one counts
    state["on"] = True
    c.now += 60
    assert k.wait(lambda: None, lambda: False) >= 1000


def test_the_limit_is_per_process_not_per_streak():
    """ICE, GLACIER and the next set follow each other without a gap."""
    k, c = make(
        lambda c: {int(c.now // 800): ICE} if c.now < 4000 else {},
        longest=1000,
    )
    k.wait(lambda: None, lambda: False)
    assert c.now >= 4000


def test_a_new_stage_next_to_a_hung_one_is_waited_for():
    k, c = make(
        lambda c: {5: ICE} | ({6: GL} if 2000 <= c.now < 2500 else {}),
        longest=1000,
    )
    k.wait(lambda: None, lambda: False)
    assert 1000 <= c.now < 1100
    c.now = 2000.0
    k.wait(lambda: None, lambda: False)
    assert 2500 <= c.now < 2600


def test_a_reused_pid_is_another_process():
    k, c = make(
        lambda c: {5: ICE},
        start=lambda p: 1 if c.now < 900 else 2,
        longest=1000,
    )
    k.wait(lambda: None, lambda: c.now >= 1700)
    assert c.now >= 1700


def test_an_unreadable_reading_frees_the_worker_but_forgets_nothing():
    state = {"x": {5: ICE}}
    k, c = make(lambda c: state["x"], longest=1000)
    k.wait(lambda: None, lambda: False)
    state["x"] = None
    c.now += 60
    assert k.wait(lambda: None, lambda: False) == 0
    state["x"] = {5: ICE}
    c.now += 60
    assert k.wait(lambda: None, lambda: False) == 0


def test_the_machine_is_not_asked_more_often_than_every_period():
    n = []
    k, c = make(lambda c: n.append(1) or [])
    for _ in range(100):
        k.wait(lambda: None, lambda: False)
    assert len(n) == 1
    c.now += 21
    k.wait(lambda: None, lambda: False)
    assert len(n) == 2


def fake_smi(tmp_path, monkeypatch, body):
    f = tmp_path / "nvidia-smi"
    f.write_text(f"#!/bin/bash\n{body}\n")
    f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")


def test_the_real_reader_never_raises(monkeypatch, tmp_path):
    fake_smi(tmp_path, monkeypatch, "printf '12\\n 34\\nN/A\\n\\n[x]\\n'")
    assert courtesy.gpu_apps("0") == [12, 34]
    fake_smi(tmp_path, monkeypatch, "echo 12; exit 9")
    assert courtesy.gpu_apps("0") is None
    assert courtesy.command_of(2**22 + 5) == ""
    assert "python" in courtesy.command_of(os.getpid())
    assert courtesy.start_of(os.getpid()) > 0
    assert courtesy.start_of(2**22 + 5) == 0


def test_a_hung_reader_costs_its_time_limit_once(monkeypatch, tmp_path):
    fake_smi(tmp_path, monkeypatch, "trap '' TERM; echo $$ > $0.p; sleep 60")
    monkeypatch.setattr(courtesy, "READ", 1.0)
    k = courtesy.Courtesy("1")
    t = time.monotonic()
    assert k.stages() is None
    assert 0.9 <= time.monotonic() - t < 4
    t = time.monotonic()
    assert k.stages() is None  # blind for a while: not asked again
    assert time.monotonic() - t < 0.2


def test_the_job_callback_waits_and_still_reports_the_stop(monkeypatch):
    calls = []

    class S:
        def beat(self, rid):
            calls.append(rid)

    class K:
        def wait(self, beat, stop):
            beat()
            calls.append(("stop", stop()))

    lab = worker.Lab.__new__(worker.Lab)
    lab.stream, lab.courtesy, lab.term, lab.end = S(), K(), False, 2**40
    assert lab.halt("t1")() is False
    assert calls == ["t1", "t1", ("stop", False)]
    lab.term = True
    assert lab.halt("t1")() is True
