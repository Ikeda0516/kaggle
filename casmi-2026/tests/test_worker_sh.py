"""tools/worker.sh (11-16): the GPU worker's choices, run on a copy of the repo layout with a stub GPU reading."""

import os, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def setup(tmp, used="100"):
    (tmp / "tools").mkdir()
    shutil.copy(ROOT / "tools/worker.sh", tmp / "tools/worker.sh")
    smi = tmp / "smi.sh"
    smi.write_text(f"#!/bin/bash\necho {used}\n")
    smi.chmod(0o755)
    for d in ("pending", "running", "done", "failed"):
        (tmp / "jobq" / d).mkdir(parents=True)
    return {
        **os.environ,
        "WORKER_SMI": str(smi),
        "WORKER_ONCE": "1",
        "WORKER_LOCKTAG": f"_test_{os.getpid()}",
        "WORKER_RECHECK_S": "0",
    }


def job(
    tmp,
    name,
    body="echo ran $CUDA_VISIBLE_DEVICES $CASMI_MACHINE > out_$(basename $0 .sh)",
    head="",
):
    (tmp / "jobq/pending" / name).write_text(f"#!/bin/bash\n{head}{body}\n")


def run(tmp, env, m="local", g="0"):
    subprocess.run(
        ["bash", str(tmp / "tools/worker.sh"), m, g],
        env=env,
        cwd=tmp,
        timeout=60,
    )


def test_takes_the_first_job_in_name_order_and_records_it(tmp_path):
    env = setup(tmp_path)
    job(tmp_path, "20_b.sh")
    job(tmp_path, "10_a.sh")
    run(tmp_path, env)
    assert (tmp_path / "out_10_a").read_text().strip() == "ran 0 local" and (
        tmp_path / "jobq/done/10_a.sh"
    ).exists()
    assert (
        tmp_path / "jobq/pending/20_b.sh"
    ).exists() and "END 10_a.sh rc=0" in (
        tmp_path / "logs/worker.log"
    ).read_text()


def test_busy_gpu_takes_nothing(tmp_path):
    env = setup(tmp_path, used="9000")
    job(tmp_path, "10_a.sh")
    run(tmp_path, env)
    assert (tmp_path / "jobq/pending/10_a.sh").exists()


def test_machine_gpu_and_needs_headers(tmp_path):
    env = setup(tmp_path)
    job(tmp_path, "10_dlbox_only.sh", head="# machine: dlbox\n")
    job(tmp_path, "11_gpu2.sh", head="# gpu: 2\n")
    job(tmp_path, "12_needs.sh", head="# needs: work/x.done\n")
    job(tmp_path, "13_ok.sh")
    run(tmp_path, env)
    assert (tmp_path / "jobq/done/13_ok.sh").exists() and len(
        list((tmp_path / "jobq/pending").iterdir())
    ) == 3
    run(tmp_path, env, m="dlbox", g="2")
    assert (tmp_path / "jobq/done/10_dlbox_only.sh").exists()


def test_failure_odd_names_and_stop(tmp_path):
    env = setup(tmp_path)
    job(tmp_path, "10_fail.sh", body="exit 3")
    job(tmp_path, "x y.sh")
    (tmp_path / "jobq/pending/l.sh").symlink_to(
        tmp_path / "jobq/pending/x y.sh"
    )
    run(tmp_path, env)
    assert (tmp_path / "jobq/failed/10_fail.sh").exists() and (
        tmp_path / "jobq/pending/x y.sh"
    ).exists()
    run(tmp_path, env)
    assert (tmp_path / "jobq/pending/l.sh").is_symlink()  # a link is never run
    job(tmp_path, "20_c.sh")
    (tmp_path / "jobq/STOP").write_text("")
    run(tmp_path, env)
    assert (tmp_path / "jobq/pending/20_c.sh").exists()


def test_orphans_are_requeued_timeouts_and_bad_readings(tmp_path):
    env = setup(tmp_path)
    run_dir = tmp_path / "jobq/running_local_g0"
    run_dir.mkdir()
    (run_dir / "05_orphan.sh").write_text(
        "#!/bin/bash\necho back > out_orphan\n"
    )
    run(tmp_path, env)
    assert (
        tmp_path / "jobq/done/05_orphan.sh"
    ).exists() and "requeued 05_orphan.sh" in (
        tmp_path / "logs/worker.log"
    ).read_text()
    job(tmp_path, "10_slow.sh", head="# timeout: 1\n", body="sleep 30")
    run(tmp_path, env)
    assert (
        tmp_path / "jobq/failed/10_slow.sh"
    ).exists() and "(time limit)" in (tmp_path / "logs/worker.log").read_text()
    env2 = setup(
        tmp_path / "b" if (tmp_path / "b").mkdir() is None else None,
        used="N/A",
    )
    job(tmp_path / "b", "10_a.sh")
    run(tmp_path / "b", env2)
    assert (tmp_path / "b/jobq/pending/10_a.sh").exists() and "no reading" in (
        tmp_path / "b/logs/ALERT"
    ).read_text()


def test_a_held_gpu_lock_blocks_the_start(tmp_path):
    import fcntl

    env = setup(tmp_path)
    job(tmp_path, "10_a.sh")
    with open(f"/tmp/gpu_local_g0_test_{os.getpid()}.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        run(tmp_path, env)
    assert (tmp_path / "jobq/pending/10_a.sh").exists()
    run(tmp_path, env)
    assert (tmp_path / "jobq/done/10_a.sh").exists()


def test_a_side_jobs_gpu_memory_does_not_block_the_worker(tmp_path):
    """11-27 H-AUTOLAB: tools/gside.sh writes its job's GPU MiB to jobq/gside_mem_<M>_g<G>; a fresh value is subtracted, a stale one is not"""
    env = setup(tmp_path, used="9000")
    job(tmp_path, "10_a.sh")
    f = tmp_path / "jobq/gside_mem_local_g0"
    f.write_text("8500\n")
    old = 1_000_000_000
    os.utime(f, (old, old))
    run(tmp_path, env)
    assert (
        tmp_path / "jobq/pending/10_a.sh"
    ).exists()  # stale: still 9000 MiB in use
    f.write_text("8500\n")
    run(tmp_path, env)
    assert (
        tmp_path / "jobq/done/10_a.sh"
    ).exists()  # fresh: 500 MiB left for the worker


def test_the_worker_asks_a_side_job_to_yield_on_a_tight_gpu(tmp_path):
    env = setup(tmp_path, used="30000")
    job(tmp_path, "10_a.sh")
    (tmp_path / "jobq/gside_mem_local_g0").write_text("20000\n")
    run(tmp_path, env)
    assert (tmp_path / "jobq/gside_yield_local_g0").exists() and (
        tmp_path / "jobq/pending/10_a.sh"
    ).exists()
    (tmp_path / "jobq/gside_yield_local_g0").unlink()
    (tmp_path / "jobq/pending/10_a.sh").rename(tmp_path / "jobq/done_x.sh")
    run(tmp_path, env)
    assert not (
        tmp_path / "jobq/gside_yield_local_g0"
    ).exists()  # no job of ours waiting: no request
