"""tools/prune_dlbox_fp.py: judged H-AI runs leave DL-BoxII's /home (12-03).

The trip's stall: the unattended H-AI trainings kept 1.2 GB each on
DL-BoxII's /home until the autopilot stopped feeding (PLAN.md 12-03).
Written before the tool; the 12-03 review added: only files the PC holds
with the same size, no "__mg" sibling, no link on the way, a failed log
line stops the removal, the usual ssh options.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

import prune_dlbox_fp as pf  # noqa: E402

JUDGE = (
    "when\ttag\tref\trule\tA\n"
    "12-03 05:30\tai1203_1_fs\tx\tB\t0.1\n"
    "12-03 08:56\tai1203_3_fs\tx\tB\t0.6\n"
    "11-17 19:23\tft_nobce_f1_e1\tx\tC\t0.6\n"
    "12-03 09:00\tai1203_9_fs\tx\tB\t0.6\n"
    "12-03 09:00\tai1203_2_fs; rm -rf ~\tx\tB\t0.6\n"
    "12-03 09:00\tai１２０３_7_fs\tx\tB\t0.6\n"
)
FILES = ("model.pt", "pred_A.npz", "spec_B.npz", "args.json", "result.json")


def test_only_judged_ai_runs_with_a_local_copy(tmp_path):
    for t in ("ai1203_1_fs", "ai1203_3_fs", "ft_nobce_f1_e1"):
        (tmp_path / t).mkdir()
        (tmp_path / t / "result.json").write_text("{}")
    got = pf.candidates(JUDGE, tmp_path)
    assert got == ["ai1203_1_fs", "ai1203_3_fs"]


def test_the_manifest_lists_the_big_files_with_their_sizes(tmp_path):
    d = tmp_path / "ai1203_1_fs"
    d.mkdir()
    (d / "model.pt").write_text("x" * 7)
    (d / "pred_A.npz").write_text("x" * 3)
    (d / "spec_B.npz").write_text("")  # empty: not a copy
    (d / "result.json").write_text("{}")
    (d / "notes.npz").write_text("x")
    assert pf.manifest(["ai1203_1_fs", "ai1203_9_fs"], tmp_path) == [
        "ai1203_1_fs", "model.pt", "7", "ai1203_1_fs", "pred_A.npz", "3",
    ]


def make_remote(home, size=10):
    for base in ("kg/casmi/work/fp", "kg/casmi/work_sim10k_strict/fp"):
        for d in ("ai1203_1_fs", "ai1203_1_fs__mg", "keep_me"):
            p = home / base / d
            p.mkdir(parents=True)
            for f in FILES:
                (p / f).write_text("x" * size)
    (home / "casmi/logs").mkdir(parents=True)


def remote(home, *args):
    return subprocess.run(
        ["bash", "-s", "--", *args],
        input=pf.REMOTE, text=True, capture_output=True,
        env=dict(os.environ, HOME=str(home)), timeout=60,
    )


def test_only_files_with_the_same_size_on_the_pc_go(tmp_path):
    home = tmp_path / "home"
    make_remote(home)
    r = remote(home, "ai1203_1_fs", "model.pt", "10",
               "ai1203_1_fs", "pred_A.npz", "9",          # other size
               "ai1203_1_fs", "result.json", "10",        # never
               "ai1203_1_fs", "../../x", "10",
               "ai1203_1/../../x_fs", "model.pt", "10",
               "keep_me", "model.pt", "10")
    assert r.returncode == 0, r.stderr
    for base in ("kg/casmi/work/fp", "kg/casmi/work_sim10k_strict/fp"):
        left = sorted(p.name for p in (home / base / "ai1203_1_fs").iterdir())
        assert left == ["args.json", "pred_A.npz", "result.json",
                        "spec_B.npz"]
        assert len(list((home / base / "ai1203_1_fs__mg").iterdir())) == 5
        assert (home / base / "keep_me/model.pt").exists()
    gone = r.stdout.splitlines()
    assert len(gone) == 2 and all(x.endswith("ai1203_1_fs/model.pt")
                                  for x in gone)
    log = (home / "casmi/logs/cleanup_auto_fp.txt").read_text()
    assert log.count("model.pt") == 2 and "keep_me" not in log


def test_no_link_on_the_way(tmp_path):
    home = tmp_path / "home"
    make_remote(home)
    other = tmp_path / "other"
    (other / "fp/ai1203_1_fs").mkdir(parents=True)
    (other / "fp/ai1203_1_fs/model.pt").write_text("x" * 10)
    real = home / "kg/casmi/work_sim10k_strict"
    real.rename(tmp_path / "moved")
    os.symlink(other, real)  # a linked parent
    d = home / "kg/casmi/work/fp/ai1203_1_fs"
    (d / "model.pt").unlink()
    os.symlink(other / "fp/ai1203_1_fs/model.pt", d / "model.pt")
    r = remote(home, "ai1203_1_fs", "model.pt", "10")
    assert r.returncode == 0 and r.stdout == ""
    assert (other / "fp/ai1203_1_fs/model.pt").read_text() == "x" * 10


def test_a_failed_log_line_stops_the_removal(tmp_path):
    home = tmp_path / "home"
    make_remote(home)
    (home / "casmi/logs").rmdir()
    r = remote(home, "ai1203_1_fs", "model.pt", "10")
    assert r.returncode == 3
    assert (home / "kg/casmi/work/fp/ai1203_1_fs/model.pt").exists()


def test_once_an_hour_the_command_and_the_local_log(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **k):
        calls.append((cmd, k.get("input"), k.get("timeout")))
        out = "12-03 23:00 10 /h/kg/casmi/work/fp/ai1203_1_fs/model.pt\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(pf.subprocess, "run", fake_run)
    fp = tmp_path / "fp"
    (fp / "ai1203_1_fs").mkdir(parents=True)
    (fp / "ai1203_1_fs/result.json").write_text("{}")
    (fp / "ai1203_1_fs/model.pt").write_text("x" * 10)
    judge = tmp_path / "judge.tsv"
    judge.write_text(JUDGE)
    log = tmp_path / "cleanup.txt"
    args = dict(judge=judge, local_fp=fp, stamp=tmp_path / "stamp", log=log)
    assert pf.main(now=1e9, **args) == 0
    cmd, given, timeout = calls[0]
    assert cmd[0] == "ssh" and "BatchMode=yes" in cmd
    assert cmd[cmd.index("dlbox") + 1:] == [
        "bash", "-s", "--", "ai1203_1_fs", "model.pt", "10"]
    assert given == pf.REMOTE and timeout == 300
    assert "dlbox 12-03 23:00 10" in log.read_text()
    assert pf.main(now=1e9 + 1800, **args) == 0
    assert len(calls) == 1
    assert pf.main(now=1e9 + 3700, **args) == 0
    assert len(calls) == 2


def test_nothing_to_do_needs_no_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pf.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no ssh")),
    )
    judge = tmp_path / "judge.tsv"
    judge.write_text(JUDGE)
    (tmp_path / "ai1203_1_fs").mkdir()
    (tmp_path / "ai1203_1_fs/result.json").write_text("{}")  # small only
    assert pf.main(judge=judge, local_fp=tmp_path, stamp=tmp_path / "s",
                   log=tmp_path / "l", now=5.0) == 0


def test_autojudge_survives_a_failing_prune(tmp_path, monkeypatch):
    src = (REPO / "tools/autojudge.py").read_text()
    i = src.index("prune_dlbox_fp.main()")
    block = src[src.rindex("try:", 0, i):src.index("return 0", i)]
    assert "except Exception" in block
