"""tools/pub_12h.sh (11-16): the windows and the retry cap, with a stub autosub."""

import os, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def setup(tmp, rc):
    (tmp / "tools").mkdir()
    s = (
        (ROOT / "tools/pub_12h.sh")
        .read_text()
        .replace("cd /mnt/c/Users/xlq/large/kg/casmi", f"cd {tmp}")
    )
    s = s.replace("/tmp/casmi_pub12h.lock", str(tmp / "lock"))
    (tmp / "tools/pub_12h.sh").write_text(s)
    (tmp / "tools/autosub.py").write_text(
        f"import sys; print('stub'); sys.exit({rc})\n"
    )
    return tmp


def run(tmp, hm):
    subprocess.run(
        ["bash", str(tmp / "tools/pub_12h.sh")],
        env={**os.environ, "PUB_NOW_HM": hm},
        cwd=tmp,
        timeout=60,
    )


def test_window_runs_once(tmp_path):
    # 12-04 (user: 2 hours instead of 12): 12 windows from 09:10 JST
    t = setup(tmp_path, 0)
    log = t / "logs/pub_12h.log"
    run(t, "1000")
    run(t, "1109")
    assert len(list((t / "logs/pub_runs").glob("*_w00"))) == 1
    assert log.read_text().count("stub") == 1
    run(t, "1110")
    assert len(list((t / "logs/pub_runs").glob("*_w01"))) == 1
    assert log.read_text().count("stub") == 2
    run(t, "0830")  # yesterday's last window (07:10-08:59)
    assert len(list((t / "logs/pub_runs").glob("*_w11"))) == 1
    assert log.read_text().count("stub") == 3
    run(t, "0905")  # 09:00-09:09: no run
    run(t, "0830")
    assert log.read_text().count("stub") == 3
    run(t, "2300")  # (23:00 - 09:10) // 2 h = 6
    assert len(list((t / "logs/pub_runs").glob("*_w06"))) == 1
    run(t, "2310")
    assert len(list((t / "logs/pub_runs").glob("*_w07"))) == 1
    # (00:09 of the next day maps to the same key: tests/test_dlbox_autopilot.py, the same formula)


def test_one_alert_a_day_for_failures(tmp_path):
    # review: 3 tries in each of 12 windows must not give 12 ALERT lines
    t = setup(tmp_path, 2)
    for hm in ("1000", "1000", "1000", "1200", "1200", "1200"):
        run(t, hm)
    assert (t / "logs/ALERT").read_text().count("failed 3 times") == 1


def test_failures_are_capped(tmp_path):
    t = setup(tmp_path, 2)
    for _ in range(5):
        run(t, "1000")
    assert (t / "logs/pub_12h.log").read_text().count(
        "stub"
    ) == 3 and "failed 3 times" in (t / "logs/ALERT").read_text()
