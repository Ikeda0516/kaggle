"""11-27 H-AUTOLAB: tools/agentlab_gate.py accepts only well-formed experiment code, never runs it, refuses cheats, links and oversize,
keeps its store outside the repo, counts every looked-at directory toward the daily cap, and registers names and numbers only."""

import importlib.util, json, os
from pathlib import Path
import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1]
RUN = "20261127_1900"


@pytest.fixture
def G(tmp_path, monkeypatch):
    root, home = tmp_path / "repo", tmp_path / "home"
    monkeypatch.setenv("AGENTLAB_ROOT", str(root))
    monkeypatch.setenv("AGENTLAB_HOME", str(home))
    monkeypatch.setenv("CASMI_CHAIN", str(tmp_path / "chain"))
    (tmp_path / "chain").mkdir()
    root.mkdir()
    home.mkdir()
    (root / "PLAN.md").write_text("# plan\n")
    pd.DataFrame(
        dict(
            molecule_id=["m_abc123"] + [f"m_{i:06x}" for i in range(120)],
            ik14c=["ABCDEFGHIJKLMN"] + [f"KEY{i:011d}" for i in range(120)],
        )
    ).to_parquet(tmp_path / "chain/ans_np3.parquet")
    pd.DataFrame(
        dict(set=["np3"], real_id=["m_abc123"], opaque_id=["q_0123456789ab"])
    ).to_parquet(home / "idmap.parquet")
    spec = importlib.util.spec_from_file_location(
        "agentlab_gate", R / "tools/agentlab_gate.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    calls = []
    monkeypatch.setattr(m, "remote", lambda cmd: calls.append(cmd))
    return m, root, home, calls


def exp(root, dname, main="print('hi')\n", run=RUN, **over):
    d = root / "exp/ideas" / run / "code" / dname
    d.mkdir(parents=True)
    sp = dict(
        name=dname,
        type="rerank",
        gpu_hours=2,
        gpu_mem_gb=8,
        hypothesis="point clouds 「ユーザーの決定」",
        trust_cv_link="x",
        papers=["arXiv:1"],
    )
    sp.update(over)
    (d / "main.py").write_text(main)
    (d / "spec.json").write_text(json.dumps(sp))
    return d


def chk(m, d, name=None):
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        return m.check(fd, name or d.name, m.secrets())
    finally:
        os.close(fd)


def test_accepts_a_good_experiment_and_registers_it(G):
    m, root, home, calls = G
    exp(root, "pc_rerank")
    assert m.main([RUN]) == 0
    d = home / "code/a112719_pc_rerank"
    assert (d / "main.py").read_text() == "print('hi')\n"
    job = [
        p
        for p in d.iterdir()
        if p.name.endswith("_agent_a112719_pc_rerank.sh")
    ][0].read_text()
    assert (
        "# gpu-mem-gb: 8" in job
        and "# timeout: 14400" in job
        and "bash tools/agentrun.sh a112719_pc_rerank 2" in job
        and "agentpack/sets.json" in job
    )
    assert any(c[0] == "rsync" for c in calls) and all(
        "BatchMode=yes" in c for c in calls if c[0] in ("ssh", "scp")
    )
    reg = (home / "registry.tsv").read_text()
    assert "a112719_pc_rerank" in reg and "「" not in reg
    plan = (root / "PLAN.md").read_text()
    assert (
        "a112719_pc_rerank" in plan and "point clouds" not in plan
    )  # names and numbers only
    assert not (root / "agentlab").exists()  # nothing of the agent in the repo


@pytest.mark.parametrize(
    "name,kw,extra,why",
    [
        ("cheat_id", dict(main="x = 'm_abc123'\n"), None, "content check"),
        ("cheat_key", dict(main="# ABCDEFGHIJKLMN\n"), None, "content check"),
        (
            "cheat_opaque",
            dict(main="x = 'q_0123456789ab'\n"),
            None,
            "content check",
        ),
        ("bad_hours", dict(gpu_hours=9), None, "gpu_hours"),
        ("big_mem", dict(gpu_mem_gb=30), None, "gpu_mem_gb"),
        ("bad_type", dict(type="shell"), None, "spec.type"),
        ("bad_name_x", dict(name="other"), None, "spec.name"),
        ("no_compile", dict(main="def (:\n"), None, "does not compile"),
        ("has_link", {}, "link", "not a regular file"),
        ("bad_ext", {}, "bin", "bad file name"),
        ("too_big", {}, "big", "too big"),
    ],
)
def test_refusal_reasons(G, name, kw, extra, why):
    m, root, home, calls = G
    d = exp(root, name, **kw)
    if extra == "link":
        os.symlink("/etc/passwd", d / "x.txt")
    if extra == "bin":
        (d / "w.bin").write_bytes(b"\0")
    if extra == "big":
        (d / "big.txt").write_text("a" * 310_000)
    with pytest.raises(ValueError) as e:
        chk(m, d)
    assert why in str(e.value)
    if why == "content check":
        assert "secret" in (
            home / "gate_detail.log"
        ).read_text() and "m_abc123" not in str(e.value)


def test_a_linked_code_directory_or_experiment_is_not_followed(G, tmp_path):
    m, root, home, calls = G
    elsewhere = tmp_path / "keys"
    elsewhere.mkdir()
    (elsewhere / "kaggle.json").write_text("{}")
    (root / "exp/ideas" / RUN).mkdir(parents=True)
    os.symlink(elsewhere, root / "exp/ideas" / RUN / "code")
    assert m.main([RUN]) == 0 and not (home / "code").exists() and calls == []
    run2 = "20261127_0700"
    (root / "exp/ideas" / run2 / "code").mkdir(parents=True)
    os.symlink(elsewhere, root / "exp/ideas" / run2 / "code" / "keys_dir")
    assert (
        m.main([run2]) == 0
        and calls == []
        and "refuse keys_dir: not a plain directory"
        in (root / "logs/agentlab/gate_1127.log").read_text()
    )


def test_two_per_run_refusals_count_and_dry_writes_nothing(G):
    m, root, home, calls = G
    for n in ("aaa", "bbb", "ccc"):
        exp(root, n)
    m.main([RUN, "--dry"])
    assert (
        not (home / "registry.tsv").exists()
        and not (root / "logs/agentlab/gate_1127.log").exists()
        and calls == []
    )
    m.main([RUN, "--max", "3"])
    log = (root / "logs/agentlab/gate_1127.log").read_text()
    assert "refuse ccc: at most 2 experiments per run" in log
    run2 = "20261127_0700"
    exp(root, "bad_hours", run=run2, gpu_hours=9)
    exp(root, "ddd", run=run2)
    m.main(
        [run2, "--max", "3"]
    )  # bad_hours (refused) uses the 3rd look of the day
    log = (root / "logs/agentlab/gate_1127.log").read_text()
    assert "refuse ddd: the daily cap 3 is reached" in log
    assert (
        len(
            [
                p
                for p in (home / "code").iterdir()
                if not p.name.startswith(".")
            ]
        )
        == 2
    )


def test_fail_closed_without_answer_files(G, tmp_path):
    m, root, home, calls = G
    (tmp_path / "chain/ans_np3.parquet").unlink()
    (home / "idmap.parquet").unlink()
    exp(root, "aaa")
    m.main([RUN])
    assert (
        "refuse all: no answer files"
        in (root / "logs/agentlab/gate_1127.log").read_text()
        and calls == []
    )
