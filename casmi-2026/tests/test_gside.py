"""11-27 H-AUTOLAB: tools/gside.sh (a second, GPU-utilisation-gated job stream per GPU) and tools/agentrun.sh (agent code in the keyless box)."""

import os, shutil, subprocess
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tools").mkdir()
    shutil.copy(R / "tools/gside.sh", tmp_path / "tools/gside.sh")
    (tmp_path / "jobq/gside").mkdir(parents=True)
    return tmp_path


def job(repo, name, body, **hdr):
    h = "".join(f"# {k.replace('_', '-')}: {v}\n" for k, v in hdr.items())
    (repo / "jobq/gside" / name).write_text(
        f"#!/bin/bash\n# machine: dlbox\n{h}{body}\n"
    )


def run(repo, smi, ram_gb=100, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("GSIDE_")}
    (repo / "meminfo").write_text(
        f"MemTotal: 131000000 kB\nMemAvailable: {ram_gb * 1048576} kB\n"
    )
    e.update(
        dict(
            GSIDE_SMI=f"echo {smi}",
            GSIDE_ONCE="1",
            GSIDE_GAP_S="0",
            GSIDE_WATCH_S="0.2",
            GSIDE_APPS="true",
            GSIDE_MEMINFO=str(repo / "meminfo"),
        ),
        **env,
    )
    return subprocess.run(
        ["bash", str(repo / "tools/gside.sh"), "dlbox", "1"],
        capture_output=True,
        text=True,
        env=e,
        cwd=repo,
        timeout=90,
    )


def test_runs_a_job_when_the_gpu_is_idle_and_has_room(repo):
    job(
        repo, "0001_a.sh", 'echo "$CUDA_VISIBLE_DEVICES" > ran_a', gpu_mem_gb=8
    )
    run(repo, "3, 40000")
    assert (repo / "ran_a").read_text().strip() == "1" and (
        repo / "jobq/gside_done/0001_a.sh"
    ).exists()


def test_waits_while_the_gpu_is_busy_or_short_of_memory(repo):
    job(repo, "0001_a.sh", "touch ran_a", gpu_mem_gb=16)
    run(repo, "80, 40000")
    assert not (repo / "ran_a").exists()  # busy
    run(repo, "0, 20000")
    assert not (repo / "ran_a").exists()  # 16 GB + 6000 MiB margin > 20000 MiB
    run(repo, "x, y")
    assert not (repo / "ran_a").exists()  # unreadable
    run(repo, "0, 30000")
    assert (repo / "ran_a").exists()


def test_skips_unmet_needs_other_gpu_other_machine_and_links(repo):
    job(repo, "0001_a.sh", "touch ran_a", needs="/nonexistent/x")
    job(repo, "0002_b.sh", "touch ran_b", gpu=2)
    (repo / "jobq/gside/0003_c.sh").write_text(
        "#!/bin/bash\n# machine: local\ntouch ran_c\n"
    )
    (repo / "elsewhere.sh").write_text("touch ran_link\n")
    os.symlink(repo / "elsewhere.sh", repo / "jobq/gside/0000_l.sh")
    job(repo, "0004_d.sh", "touch ran_d")
    run(repo, "0, 40000")
    assert [p.name for p in repo.iterdir() if p.name.startswith("ran_")] == [
        "ran_d"
    ]


def test_a_failed_job_goes_to_failed_and_stop_file_stops(repo):
    job(repo, "0001_a.sh", "exit 3")
    run(repo, "0, 40000")
    assert (repo / "jobq/gside_failed/0001_a.sh").exists()
    (repo / "jobq/GSIDE_STOP").touch()
    job(repo, "0002_b.sh", "touch ran_b")
    run(repo, "0, 40000")
    assert not (repo / "ran_b").exists()


def test_waits_for_ram_and_for_the_workers_job_to_settle(repo):
    job(repo, "0001_a.sh", "touch ran_a", gpu_mem_gb=4)
    run(repo, "0, 40000", ram_gb=10)
    assert not (repo / "ran_a").exists()
    w = repo / "jobq/running_dlbox_g1"
    w.mkdir(parents=True)
    (w / "0009_main.sh").write_text("x")
    run(repo, "0, 40000")
    assert not (repo / "ran_a").exists()  # the worker's job started just now
    run(repo, "0, 40000", GSIDE_SETTLE_S="0")
    assert (repo / "ran_a").exists()


def test_a_job_over_its_gpu_memory_is_killed(repo):
    job(
        repo,
        "0001_a.sh",
        "echo $$ > pid_a; sleep 60; touch survived",
        gpu_mem_gb=4,
    )
    (repo / "apps.sh").write_text(
        f'#!/bin/bash\n[ -f {repo}/pid_a ] && echo "$(cat {repo}/pid_a), 50000"\n'
    )
    (repo / "apps.sh").chmod(0o755)
    run(repo, "0, 40000", GSIDE_APPS=str(repo / "apps.sh"))
    assert (repo / "jobq/gside_failed/0001_a.sh").exists() and not (
        repo / "survived"
    ).exists()
    assert (
        "killed: GPU memory" in (repo / "logs/gside.log").read_text()
        and (repo / "jobq/gside_mem_dlbox_g1").read_text().strip() == "0"
    )


def test_unreadable_memory_kills_and_leftovers_are_not_rerun(repo):
    job(
        repo,
        "0001_a.sh",
        "echo $$ > pid_a; sleep 60; touch survived",
        gpu_mem_gb=4,
    )
    (repo / "apps.sh").write_text(
        f'#!/bin/bash\n[ -f {repo}/pid_a ] && echo "$(cat {repo}/pid_a), [N/A]"\n'
    )
    (repo / "apps.sh").chmod(0o755)
    run(
        repo,
        "0, 40000",
        GSIDE_APPS=str(repo / "apps.sh"),
        GSIDE_KILL_WAIT_S="1",
    )
    assert (
        (repo / "jobq/gside_failed/0001_a.sh").exists()
        and not (repo / "survived").exists()
        and "unreadable x3" in (repo / "logs/gside.log").read_text()
    )
    (repo / "jobq/gside_running_dlbox_g1").mkdir(exist_ok=True)
    (repo / "jobq/gside_running_dlbox_g1/0002_left.sh").write_text(
        "#!/bin/bash\ntouch ran_left\n"
    )
    run(repo, "0, 40000")
    assert (repo / "jobq/gside_failed/0002_left.sh").exists() and not (
        repo / "ran_left"
    ).exists()


def test_a_yield_request_requeues_the_side_job(repo):
    job(
        repo,
        "0001_a.sh",
        "touch started_a; sleep 60; touch survived",
        gpu_mem_gb=4,
    )
    (repo / "yield.sh").write_text(
        f"#!/bin/bash\n[ -f {repo}/started_a ] && touch {repo}/jobq/gside_yield_dlbox_g1\ntrue\n"
    )
    (repo / "yield.sh").chmod(0o755)
    run(
        repo,
        "0, 40000",
        GSIDE_APPS=str(repo / "yield.sh"),
        GSIDE_KILL_WAIT_S="1",
    )
    assert (
        (repo / "jobq/gside/0001_a.sh").exists()
        and not (repo / "survived").exists()
        and "YIELD" in (repo / "logs/gside.log").read_text()
    )
    run(repo, "0, 40000")
    assert (
        repo / "jobq/gside/0001_a.sh"
    ).exists()  # no new start while the request is fresh


@pytest.fixture
def base(tmp_path):
    for d in (
        "in/agentcode_tt1",
        "in/agentpack",
        "in/comp_full",
        "run",
        "env/bin",
    ):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "in/agentcode_tt1/main.py").write_text("print(1)\n")
    (tmp_path / "in/agentpack/sets.json").write_text("{}")
    return tmp_path


def boxes(out):
    """the dry output of tools/agentrun.sh -> (box 1 from its bwrap to the end of its command, box 2 likewise)"""
    a = out.splitlines()
    s = [i for i, x in enumerate(a) if x == "bwrap"]
    assert len(s) == 2, s

    def cut(lo, hi):
        seg = a[lo:hi]
        k = seg.index("timeout")
        return seg[: k + 5]  # timeout -k 60 SECONDS CMD...

    t1 = a[s[0] : s[1]]
    e1 = s[0] + t1.index("timeout") + 7  # python -I main.py
    return a[s[0] : e1], a[s[1] :]


def ro_of(a):
    return {
        a[i + 2]: a[i + 1] for i in range(len(a) - 2) if a[i] == "--ro-bind"
    }


def test_agentrun_runs_the_code_box_then_the_post_box(base, tmp_path):
    e = dict(
        os.environ,
        DBOX_BASE=str(base),
        DBOX_DRY="1",
        CUDA_VISIBLE_DEVICES="2",
        AGENTLAB_OUT=str(tmp_path / "out"),
    )
    r = subprocess.run(
        ["bash", str(R / "tools/agentrun.sh"), "tt1", "3"],
        capture_output=True,
        text=True,
        env=e,
    )
    assert r.returncode == 0, r.stderr
    b1, b2 = boxes(r.stdout)
    ro1, ro2 = ro_of(b1), ro_of(b2)
    assert ro1["/kaggle/input/agentcode"] == str(
        base / "in/agentcode_tt1"
    ) and ro1["/kaggle/input/agentpack"] == str(base / "in/agentpack")
    assert (
        ro1["/kaggle/input/comp"] == str(base / "in/comp_full")
        and "--unshare-net" in b1
        and "/dev/nvidia2" in b1
    )
    c1 = b1[b1.index("timeout") :]
    assert (
        c1[3:]
        == ["10800", "python", "-I", "/kaggle/input/agentcode/main.py"][0:1]
        + c1[4:]
        and c1[4:7] == ["python", "-I", "/kaggle/input/agentcode/main.py"]
        and c1[3] == "10800"
    )
    assert (
        ro2["/kaggle/input/agentout"] == str(base / "in/agentout_tt1")
        and "/kaggle/input/agentcode" not in ro2
        and "/dev/nvidia2" not in b2
    )
    c2 = b2[b2.index("timeout") :]
    assert c2[3] == "3600" and c2[4:7] == [
        "python",
        "-I",
        "/kaggle/input/casmi_tools/agentpost.py",
    ]
    assert (base / "in/agenttools_tt1/agentpost.py").exists() and (
        base / "in/agenttools_tt1/metric.py"
    ).exists()
    assert ro2["/kaggle/input/casmi_tools"] == str(base / "in/agenttools_tt1")
    for bad in (["../tt1", "3"], ["tt1", "9"], ["TT1", "3"], ["nosuch", "3"]):
        assert (
            subprocess.run(
                ["bash", str(R / "tools/agentrun.sh")] + bad,
                capture_output=True,
                text=True,
                env=e,
            ).returncode
            != 0
        ), bad
    assert (
        subprocess.run(
            ["bash", str(R / "tools/agentrun.sh"), "tt1", "3"],
            capture_output=True,
            text=True,
            env={**e, "CUDA_VISIBLE_DEVICES": "0,1"},
        ).returncode
        != 0
    )


def test_agentrun_can_mount_a_leak_free_train_of_one_cv_set(base, tmp_path):
    """11-28 H-CONTRAST-V3: AGENT_COMP=<set>_comp mounts $B/in/<set>_comp (the chain's train without that set's query rows) as
    /kaggle/input/comp instead of comp_full; only plain names of an existing directory are accepted"""
    (base / "in/b1n_comp").mkdir()
    e = dict(
        os.environ,
        DBOX_BASE=str(base),
        DBOX_DRY="1",
        CUDA_VISIBLE_DEVICES="1",
        AGENTLAB_OUT=str(tmp_path / "out"),
    )
    r = subprocess.run(
        ["bash", str(R / "tools/agentrun.sh"), "tt1", "3"],
        capture_output=True,
        text=True,
        env={**e, "AGENT_COMP": "b1n_comp"},
    )
    assert r.returncode == 0, r.stderr
    b1, _ = boxes(r.stdout)
    assert ro_of(b1)["/kaggle/input/comp"] == str(base / "in/b1n_comp")
    for bad in (
        "../comp_full",
        "b1n",
        "nosuch_comp",
        "B1N_comp",
        "b1n_comp/..",
        "agentpack",
    ):
        assert (
            subprocess.run(
                ["bash", str(R / "tools/agentrun.sh"), "tt1", "3"],
                capture_output=True,
                text=True,
                env={**e, "AGENT_COMP": bad},
            ).returncode
            != 0
        ), bad
