"""tools/casmi_agent_launch.sh (11-17): request validation (CAL_DRY prints the command instead of starting a container)."""

import json, os, subprocess, time
from pathlib import Path

S = str(Path(__file__).resolve().parents[1] / "tools/casmi_agent_launch.sh")


def run(root, reqs):
    q = root / "logs/agent_req"
    q.mkdir(parents=True, exist_ok=True)
    (root / "logs/ideas").mkdir(parents=True, exist_ok=True)
    for name, body in reqs.items():
        (q / name).write_text(
            body if isinstance(body, str) else json.dumps(body)
        )
    e = dict(os.environ, CAL_DRY="1", CAL_ROOT=str(root))
    return subprocess.run(
        ["bash", S], capture_output=True, text=True, env=e
    ).stdout


def test_good_request_starts_the_entry(tmp_path):
    (tmp_path / "logs/ideas").mkdir(parents=True)
    (tmp_path / "logs/ideas/20261117_1300.prompt").write_text("p")
    out = run(
        tmp_path,
        {
            "20261117_1300.json": dict(
                id="20261117_1300",
                prompt="logs/ideas/20261117_1300.prompt",
                timeout=5400,
            )
        },
    )
    assert (
        out.strip()
        == "bash tools/dock.sh agent casmi-agent-20261117_1300 bash tools/casmi_agent_entry.sh logs/ideas/20261117_1300.prompt 20261117_1300 5400"
    )


def test_bad_requests_are_refused(tmp_path):
    (tmp_path / "logs/ideas").mkdir(parents=True)
    (tmp_path / "logs/ideas/20261117_1300.prompt").write_text("p")
    bad = {
        "a.json": dict(
            id="20261117_1300; rm -rf /",
            prompt="logs/ideas/20261117_1300.prompt",
            timeout=5400,
        ),
        "b.json": dict(id="20261117_1300", prompt="/etc/passwd", timeout=5400),
        "c.json": dict(
            id="20261117_1300",
            prompt="logs/ideas/20261117_1300.prompt",
            timeout=99999,
        ),
        "d.json": "not json",
        "20261117_1400.json": dict(
            id="20261117_1400",
            prompt="logs/ideas/20261117_1400.prompt",
            timeout=5400,
        ),
    }
    assert run(tmp_path, bad).strip() == ""
    assert (tmp_path / "logs/agent_req/started/20261117_1400.failed").exists()


def _good(tmp_path):
    (tmp_path / "logs/ideas").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs/ideas/20261127_1300.prompt").write_text("p")
    return {
        "20261127_1300.json": dict(
            id="20261127_1300",
            prompt="logs/ideas/20261127_1300.prompt",
            timeout=5400,
        )
    }


def run_ps(root, reqs, ps):
    q = root / "logs/agent_req"
    q.mkdir(parents=True, exist_ok=True)
    for name, body in reqs.items():
        (q / name).write_text(json.dumps(body))
    e = dict(os.environ, CAL_DRY="1", CAL_ROOT=str(root), CAL_PS_OUT=ps)
    return subprocess.run(
        ["bash", S], capture_output=True, text=True, env=e
    ).stdout


def test_proxy_container_does_not_block_a_start(tmp_path):
    # 11-27: casmi-agent-proxy (the squid relay, always up) matched '^casmi-agent-' and blocked every run from 11-17 to 11-27
    out = run_ps(tmp_path, _good(tmp_path), "casmi-agent-proxy\ncasmi-runtime")
    assert "casmi-agent-20261127_1300" in out


def test_a_running_idea_run_blocks_a_second(tmp_path):
    out = run_ps(
        tmp_path,
        _good(tmp_path),
        "casmi-agent-proxy\ncasmi-agent-20261127_0100",
    )
    assert out.strip() == ""
    assert (
        tmp_path / "logs/agent_req/20261127_1300.json"
    ).exists()  # left queued, not consumed


def test_failed_docker_listing_counts_as_busy(tmp_path):
    # 11-27 review 1: an empty listing from a failed docker ps must not let a second run start
    reqs = _good(tmp_path)
    q = tmp_path / "logs/agent_req"
    q.mkdir(parents=True, exist_ok=True)
    for name, body in reqs.items():
        (q / name).write_text(json.dumps(body))
    e = dict(
        os.environ,
        CAL_DRY="1",
        CAL_ROOT=str(tmp_path),
        CAL_PS_OUT="",
        CAL_PS_FAIL="1",
    )
    out = subprocess.run(
        ["bash", S], capture_output=True, text=True, env=e
    ).stdout
    assert out.strip() == "" and (q / "20261127_1300.json").exists()


def test_stale_request_is_refused(tmp_path):
    # 11-27 review 3: a request older than timeout + 1800 s was already gated as ended by casmi_ideas.sh; its output would be lost
    reqs = _good(tmp_path)
    q = tmp_path / "logs/agent_req"
    q.mkdir(parents=True, exist_ok=True)
    p = q / "20261127_1300.json"
    p.write_text(json.dumps(reqs["20261127_1300.json"]))
    old = time.time() - 5400 - 1900
    os.utime(p, (old, old))
    e = dict(
        os.environ,
        CAL_DRY="1",
        CAL_ROOT=str(tmp_path),
        CAL_PS_OUT="casmi-agent-proxy",
    )
    assert (
        subprocess.run(
            ["bash", S], capture_output=True, text=True, env=e
        ).stdout.strip()
        == ""
    )
    assert (q / "started/20261127_1300.failed").exists()


def test_lock_held_means_no_start(tmp_path):
    # 11-27 review 2: overlapping ticks; the second exits while the first holds the lock
    reqs = _good(tmp_path)
    q = tmp_path / "logs/agent_req"
    q.mkdir(parents=True, exist_ok=True)
    for name, body in reqs.items():
        (q / name).write_text(json.dumps(body))
    e = dict(
        os.environ,
        CAL_DRY="1",
        CAL_ROOT=str(tmp_path),
        CAL_PS_OUT="casmi-agent-proxy",
    )
    out = subprocess.run(
        ["flock", str(q / ".lock"), "bash", S],
        capture_output=True,
        text=True,
        env=e,
    ).stdout
    assert out.strip() == "" and (q / "20261127_1300.json").exists()


def test_ps_override_ignored_without_dry(tmp_path):
    # 11-27 review 6: CAL_PS_OUT is a test hook only (with CAL_DRY); grep the script for the guard
    assert (
        'if [ -n "$CAL_DRY" ] && [ -n "${CAL_PS_OUT+x}" ]'
        in Path(S).read_text()
    )
