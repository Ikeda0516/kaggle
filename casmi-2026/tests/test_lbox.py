"""11-24: tools/lbox.sh = tools/dbox.sh's `run` on this machine (no bubblewrap here): a Docker container with no network, read-only
inputs below /kaggle/input, /kaggle/working and /tmp the only writable binds, the environment's site-packages on PYTHONPATH, one GPU."""

import os, subprocess
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]


def dry(*args, base=None, **env):
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("DBOX_", "LBOX_"))
    }
    e.update(LBOX_DRY="1", DBOX_BASE=str(base), **env)
    r = subprocess.run(
        ["bash", str(R / "tools/lbox.sh"), *args],
        capture_output=True,
        text=True,
        env=e,
    )
    return r, r.stdout.split("\n")


@pytest.fixture
def base(tmp_path):
    for d in ("in/ds1", "run/r1/work", "env/lib/python3.13/site-packages"):
        (tmp_path / d).mkdir(parents=True)
    return tmp_path


def vols(a):
    return [a[i + 1] for i, x in enumerate(a) if x == "-v"]


def test_run_builds_a_closed_container(base):
    r, a = dry(
        "run",
        "r1",
        "--gpu",
        "0",
        "--mount",
        "ds1:/kaggle/input/datasets/o/ds1",
        "--hours",
        "3",
        "--",
        "jupyter",
        "nbconvert",
        "--execute",
        "nb.ipynb",
        base=base,
    )
    assert r.returncode == 0, r.stderr
    assert (
        "--network" in a
        and a[a.index("--network") + 1] == "none"
        and "--read-only" in a
        and "--cap-drop" in a
    )
    v = vols(a)
    assert (
        f"{base}/in/ds1:/kaggle/input/datasets/o/ds1:ro" in v
        and f"{base}/run/r1/work:/kaggle/working" in v
        and f"{base}/run/r1/tmp:/tmp" in v
    )
    assert (
        f"{base}/env/lib/python3.13/site-packages:/env:ro" in v
        and "device=0" in " ".join(a)
    )
    i = a.index("timeout")
    assert a[i : i + 4] == ["timeout", "-k", "60", str(3 * 3600)] and a[
        i + 4 : i + 8
    ] == ["python3", "-m", "nbconvert", "--execute"]
    assert "PYTHONPATH=/env" in a and (base / "run/r1/tmp").is_dir()


def test_refuses_bad_mounts_and_names(base):
    for args in (
        ["run", "r1", "--mount", "ds1:/etc/x", "--", "true"],
        ["run", "r1", "--mount", "nope:/kaggle/input/x", "--", "true"],
        ["run", "../r1", "--", "true"],
        ["run", "r2", "--", "true"],
        ["run", "r1", "--gpu", "5", "--", "true"],
        ["run", "r1"],
    ):
        r, _ = dry(*args, base=base)
        assert r.returncode != 0, args
