"""tools/gbox.sh (11-24): the local GPU box for untrusted code and pickled weights (GBOX_DRY=1 prints the docker command)."""

import os, subprocess
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]
K = Path("/home/yuma/kg/casmi")


def gb(*a, **env):
    e = dict(os.environ, GBOX_DRY="1", **env)
    return subprocess.run(
        ["bash", str(R / "tools/gbox.sh"), *map(str, a)],
        capture_output=True,
        text=True,
        env=e,
    )


@pytest.fixture
def dirs():
    if not K.is_dir():
        pytest.skip("no /home/yuma/kg/casmi here")
    b = K / "work/_gbox_test"
    [
        (b / n).mkdir(parents=True, exist_ok=True)
        for n in ("code", "deps", "out", "a0")
    ]
    yield b
    subprocess.run(["rm", "-rf", str(b)])


def test_run_is_offline_readonly_and_mounts_only_the_given_dirs(dirs):
    r = gb(
        "run",
        dirs / "code",
        dirs / "deps",
        dirs / "out",
        dirs / "a0",
        "--",
        "python",
        "x.py",
    )
    assert r.returncode == 0, r.stderr
    a = r.stdout.split("\n")
    for f in (
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "no-new-privileges",
        "65534:65534",
        "device=0",
    ):
        assert f in a
    vols = [a[i + 1] for i, x in enumerate(a) if x == "-v"]
    assert sorted(vols) == sorted(
        [
            f"{dirs}/code:/code:ro",
            f"{dirs}/deps:/deps:ro",
            f"{dirs}/out:/out",
            f"{dirs}/a0:/a/0:ro",
        ]
    )
    assert not any(".kaggle" in x or ".ssh" in x or "/mnt/c" in x for x in a)
    assert a[-3:-1] == ["python", "x.py"]


def test_run_refuses_bad_paths_and_usage(dirs):
    assert (
        gb("run", "/etc", dirs / "deps", dirs / "out", "--", "x").returncode
        != 0
    )
    assert (
        gb(
            "run",
            dirs / "code",
            dirs / "deps",
            dirs / "out",
            "/home/yuma/.kaggle",
            "--",
            "x",
        ).returncode
        != 0
    )
    assert (
        gb(
            "run",
            dirs / "code",
            dirs / "deps",
            dirs / "out",
            f"{dirs}/../../..",
            "--",
            "x",
        ).returncode
        != 0
    )
    assert (
        gb("run", dirs / "code", dirs / "deps", dirs / "out").returncode != 0
    )
    assert (
        gb(
            "run",
            dirs / "code",
            dirs / "deps",
            dirs / "out",
            "--",
            "x",
            GBOX_GPU="0;rm",
        ).returncode
        != 0
    )


def test_deps_needs_a_plain_pinned_list(dirs, tmp_path):
    ok = tmp_path / "ok.txt"
    ok.write_text("transformers==4.57.6\npeft==0.19.1\n")
    r = gb("deps", ok, dirs / "deps")
    assert r.returncode == 0, r.stderr
    a = r.stdout.split("\n")
    assert "--network" not in a and "--target" in a and "--no-deps" in a
    assert not any("/code" in x for x in a)
    for bad in (
        "-e ../repo\n",
        "git+https://x/y\n",
        "torch\n",
        "x==1 --index-url http://evil\n",
    ):
        p = tmp_path / "bad.txt"
        p.write_text(bad)
        assert gb("deps", p, dirs / "deps").returncode != 0, bad
