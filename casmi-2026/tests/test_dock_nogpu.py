"""12-15 21:14 user: 「casmiコンペでGPUを二度と使わないでください。」

tools/dock.sh must never hand a GPU to a CASMI container, and must not (re)start casmi-runtime while logs/RUNTIME_STOP exists
(NTL's keepalive calls `tools/dock.sh runtime` every 2 min). DOCK_DRY=1 prints the docker commands instead of running them.
"""

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def dry(*args):
    r = subprocess.run(
        ["bash", "tools/dock.sh", *args],
        capture_output=True,
        text=True,
        cwd=REPO,
        env=dict(os.environ, DOCK_DRY="1"),
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_no_gpu_flag_anywhere_in_dock_sh():
    assert "--gpus" not in (REPO / "tools/dock.sh").read_text()


def test_run_and_shell_start_without_a_gpu():
    for args in (("run", "echo", "hi"), ("shell",)):
        out = dry(*args).split()
        assert out[:2] == ["docker", "run"] and "--gpus" not in out


def test_runtime_is_not_started_while_the_stop_file_exists():
    assert (REPO / "logs/RUNTIME_STOP").exists(), "the user's stop switch is gone"
    out = dry("runtime")
    assert "run" not in out.split()
