"""tools/dlrt.py: the resident standby container on DL-BoxII."""

import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import dlrt  # noqa: E402  (the repository is not a package)


@pytest.fixture
def root(tmp_path, monkeypatch):
    for d in ("jobq/gside", "jobq/gside_failed", "logs", "tools"):
        (tmp_path / d).mkdir(parents=True)
    monkeypatch.setattr(dlrt, "free_gb", lambda p: 500.0)
    return tmp_path


class Fake:
    """Records the processes that would start."""

    def __init__(self):
        self.started, self.alive = [], True

    def __call__(self, cmd, **kw):
        self.started.append(" ".join(cmd))
        outer = self

        class P:
            pid = 1

            def poll(self):
                return None if outer.alive else 0

        return P()


def standby(root, fake, clock):
    s = dlrt.Standby(root, popen=fake, clock=lambda: clock[0])
    s.gpu_works = lambda gpu: True
    return s


def hold(path):
    f = open(path, "a")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def test_a_running_lane_is_left_alone(root):
    fake, clock = Fake(), [1000.0]
    held = [hold(root / f"jobq/.gside_lock_dlbox_g{g}") for g in range(3)]
    s = standby(root, fake, clock)
    for _ in range(30):
        s.lanes()
        clock[0] += 60
    assert not fake.started
    for f in held:
        f.close()


def test_a_lane_that_stays_free_is_taken_over_once(root):
    fake, clock = Fake(), [1000.0]
    held = [hold(root / f"jobq/.gside_lock_dlbox_g{g}") for g in (0, 1)]
    s = standby(root, fake, clock)
    for k in range(40):
        s.lanes()
        clock[0] += 60
        if k * 60 < dlrt.WAIT - 120:
            assert not fake.started
    assert len(fake.started) == 1
    assert "gside.sh dlbox 2" in fake.started[0]
    for f in held:
        f.close()


def test_a_short_gap_is_not_a_takeover(root):
    fake, clock = Fake(), [1000.0]
    s = standby(root, fake, clock)
    for k in range(40):
        f = [hold(root / f"jobq/.gside_lock_dlbox_g{g}") for g in range(3)]
        if k % 5 == 0:
            for x in f:
                x.close()
            f = []
        s.lanes()
        for x in f:
            x.close()
        clock[0] += 60
    assert not fake.started


@pytest.mark.parametrize("stop", ["STOP", "GSIDE_STOP", "DLRT_STOP"])
def test_stop_files_hold_the_lanes(root, stop):
    fake, clock = Fake(), [1000.0]
    (root / "jobq" / stop).touch()
    s = standby(root, fake, clock)
    for _ in range(40):
        s.lanes()
        clock[0] += 60
    assert not fake.started


def test_the_autopilot_is_replaced_only_when_it_is_silent(root):
    fake, clock = Fake(), [time.time()]
    s = standby(root, fake, clock)
    envs = []
    real = s.start
    s.start = lambda cmd, env: (envs.append(env), real(cmd, env))[1]
    last = root / "logs/autopilot_last"
    last.write_text("x")
    s.autopilot()
    assert not fake.started
    for age in (-9999, dlrt.SILENT + 10):
        os.utime(last, (time.time() - age,) * 2)
        fake.alive = False
        s.pass_ = None
        n = len(fake.started)
        s.autopilot()
        assert len(fake.started) == n + 1
    assert "dlbox_autopilot.py" in fake.started[-1]
    assert envs[-1]["CASMI_IN_CONTAINER"] == "1"
    fake.alive = True
    n = len(fake.started)
    s.autopilot()
    assert len(fake.started) == n
    s.pass_ = None
    (root / "jobq/AUTO_STOP").touch()
    s.autopilot()
    assert len(fake.started) == n


def test_a_gpu_that_does_not_work_is_not_taken_over(root):
    fake, clock = Fake(), [1000.0]
    s = standby(root, fake, clock)
    s.gpu_works = lambda gpu: False
    for _ in range(40):
        s.lanes()
        clock[0] += 60
    assert not fake.started
    assert "does not work" in (root / "logs/AUTO_ALERT").read_text()


def test_lanes_run_here_take_only_the_labs_jobs(root):
    text = (REPO / "tools/gside.sh").read_text()
    assert "CASMI_IN_CONTAINER" in text and "*_ranklab.sh" in text
    envs, clock = [], [1000.0]

    class P:
        pid = 1

        def poll(self):
            return None

    s = standby(root, None, clock)
    s.popen = lambda cmd, **k: (envs.append(k["env"]), P())[1]
    for _ in range(40):
        s.lanes()
        clock[0] += 60
    assert len(envs) == 3
    assert all(e["CASMI_IN_CONTAINER"] == "1" for e in envs)


def test_a_full_disk_does_not_end_the_loop(root, monkeypatch):
    s = standby(root, Fake(), [1000.0])

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("builtins.open", full)
    s.alert("x", "text")
    s.once()


def test_stopping_ends_the_whole_tree_below_a_lane(root, tmp_path):
    flag = tmp_path / "ended"
    save = f"sleep 3; touch {flag}; exit 0"
    inner = f"trap '{save}' TERM; while :; do sleep 0.1; done"
    cmd = ["bash", "-c", f'timeout 600 bash -c "{inner}" & wait']
    c = subprocess.Popen(cmd, start_new_session=True)
    time.sleep(1.0)
    s = standby(root, Fake(), [1000.0])
    s.child[0] = c
    s.end_lanes(wait=20)
    assert flag.exists() and not s.child


def test_the_refill_stops_when_jobs_burn(root):
    s = standby(root, Fake(), [0.0])
    for k in range(3):
        (root / f"jobq/gside_failed/z000{k}_ranklab.sh").write_text("x")
    s.refill()
    assert not list((root / "jobq/gside").iterdir())
    assert "failed" in (root / "logs/AUTO_ALERT").read_text()


@pytest.mark.parametrize("text", ["", "abc", "12"])
def test_a_damaged_counter_does_not_stop_the_refill(root, text):
    (root / "jobq/seq_dlrt").write_text(text)
    s = standby(root, Fake(), [0.0])
    s.refill()
    assert len(list((root / "jobq/gside").glob("zr*.sh"))) == dlrt.KEEP


def test_the_queue_is_refilled_with_new_names(root):
    s = standby(root, Fake(), [0.0])
    for k in range(1, 46):
        (root / f"jobq/gside/z0{k:03d}_ranklab.sh").write_text("x")
    s.refill()
    assert len(list((root / "jobq/gside").iterdir())) == 45
    for k in range(1, 31):
        (root / f"jobq/gside/z0{k:03d}_ranklab.sh").unlink()
    s.refill()
    files = sorted((root / "jobq/gside").iterdir())
    assert len(files) == dlrt.KEEP
    new = [f for f in files if "#" in f.read_text()]
    assert new and all(f.name.startswith("zr") for f in new)
    text = new[0].read_text()
    assert "# machine: dlbox" in text and "casmi.lab.worker" in text
    assert "# gpu-mem-gb: 20" in text and "# timeout: 34200" in text
    subprocess.run(["bash", "-n", str(new[0])], check=True)
    names = {f.name for f in files}
    for f in new:
        f.unlink()
    s.refill()
    again = {f.name for f in (root / "jobq/gside").iterdir()}
    assert not (again & names) - {f.name for f in files if f not in new}


def test_no_refill_when_the_lab_is_stopped_or_the_disk_is_low(
    root, monkeypatch
):
    s = standby(root, Fake(), [0.0])
    (root / "jobq/GSIDE_STOP").touch()
    s.refill()
    (root / "jobq/GSIDE_STOP").unlink()
    monkeypatch.setattr(dlrt, "free_gb", lambda p: 10.0)
    s.refill()
    assert not list((root / "jobq/gside").iterdir())
    assert "disk" in (root / "logs/AUTO_ALERT").read_text()


def test_an_idle_gpu_is_reported_once_in_a_while(root):
    clock = [1000.0]
    s = standby(root, Fake(), clock)
    (root / "jobq/gside/z0001_ranklab.sh").write_text("x")
    s.gpus = lambda: [100, 0, 90]
    for _ in range(60):
        s.watch()
        clock[0] += 60
    text = (root / "logs/AUTO_ALERT").read_text()
    assert text.count("GPU 1") == 1 and "GPU 0" not in text
    s.gpus = lambda: []
    for _ in range(60):
        s.watch()
        clock[0] += 60
    assert "cannot read" in (root / "logs/AUTO_ALERT").read_text()


def test_the_status_file_is_written_whole(root):
    s = standby(root, Fake(), [1000.0])
    s.gpus = lambda: [1, 2, 3]
    s.watch()
    import json

    st = json.loads((root / "logs/dlrt_status.json").read_text())
    assert st["gpu"] == [1, 2, 3] and st["queued"] == 0
    assert not list((root / "logs").glob("*.part"))


def test_a_failing_step_does_not_stop_the_others(root):
    s = standby(root, Fake(), [1000.0])
    done = []
    s.lanes = lambda: 1 / 0
    s.autopilot = lambda: done.append("a")
    s.refill = lambda: done.append("r")
    s.watch = lambda: done.append("w")
    s.once()
    assert done == ["a", "r", "w"]
    assert "ZeroDivisionError" in (root / "logs/AUTO_ALERT").read_text()


def test_the_start_script_mounts_only_what_it_needs():
    r = subprocess.run(
        ["bash", str(REPO / "tools/dlrt_up.sh"), "print"],
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "HOME": "/home/yuma"},
    )
    out = r.stdout
    assert r.returncode == 0, r.stderr
    assert "--restart unless-stopped" in out
    assert "--user 1008:1008" in out and "--privileged" not in out
    for d in ("/home/yuma/ntl/.venv", "/home/yuma/.kaggle"):
        assert f"type=bind,source={d},target={d},readonly" in out
    assert "docker.sock" not in out and ".ssh" not in out
    assert "/data1" not in out and "/data2" not in out
    assert "--pull=never" in out and "--stop-timeout 60" in out
    assert "--memory-swap 90g" in out
    for word in out.split():
        if "source=/home/yuma/ntl" in word:
            assert word.endswith(",readonly")


def test_a_missing_device_refuses_the_start(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "docker").write_text(f"#!/bin/bash\necho $* >> {tmp_path}/log\n")
    (bin_ / "docker").chmod(0o755)
    r = subprocess.run(
        ["bash", str(REPO / "tools/dlrt_up.sh"), "up"],
        capture_output=True,
        text=True,
        env={"PATH": f"{bin_}:{os.environ['PATH']}", "HOME": "/home/yuma"},
    )
    assert r.returncode == 1 and "missing" in r.stdout
    log = tmp_path / "log"
    assert not log.exists() or "run -d" not in log.read_text()


def test_the_autopilot_in_a_container_leaves_tmux_alone(tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setenv("CASMI_REPO", str(tmp_path))
    monkeypatch.setenv("CASMI_IN_CONTAINER", "1")
    spec = importlib.util.spec_from_file_location(
        "ap", REPO / "tools/dlbox_autopilot.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    calls = []
    monkeypatch.setattr(m, "run", lambda *a, **k: calls.append(a))
    m.ensure_workers()
    m.ensure_dlrt()
    assert not calls


def test_the_autopilot_keeps_the_container_running(tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setenv("CASMI_REPO", str(tmp_path))
    monkeypatch.delenv("CASMI_IN_CONTAINER", raising=False)
    (tmp_path / "logs").mkdir()
    spec = importlib.util.spec_from_file_location(
        "ap2", REPO / "tools/dlbox_autopilot.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    calls = []

    def fake(cmd, timeout=60, env=None):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "missing: x", "")

    monkeypatch.setattr(m, "run", fake)
    m.ensure_dlrt()
    assert calls[0][1].endswith("dlrt_up.sh") and calls[0][2] == "ensure"
    assert "casmi-dlrt" in (tmp_path / "logs/AUTO_ALERT").read_text()
