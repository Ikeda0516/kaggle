"""Phase 3 of H-TOOLING: Hydra configs, MLflow tracking, helpers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
hydra = pytest.importorskip("hydra")

from casmi import run, score, track  # noqa: E402  (src layout)

SETS = ("A1", "B1", "N2", "K2", "N3")


def compose(*overrides):
    with hydra.initialize_config_dir(str(REPO / "conf"), version_base="1.3"):
        return hydra.compose("config", list(overrides), True)


def test_outputs_stay_on_the_data_disk():
    cfg = compose()
    for d in (cfg.hydra.run.dir, cfg.hydra.sweep.dir):
        assert d.startswith("/home/yuma/kg/casmi/work/hydra/")
    assert cfg.hydra.job.chdir is False
    assert str(track.DB).startswith("/home/yuma/kg/casmi/work/mlflow/")


@pytest.mark.parametrize(
    "f", sorted((REPO / "conf/exp").glob("*.yaml")), ids=lambda f: f.stem
)
def test_every_experiment_composes(f):
    cfg = compose(f"+exp={f.stem}")
    assert cfg.name and set(cfg.steps) <= {"train", "eval"}
    run.plan(cfg, Path("/x"))


def test_the_contrast_command_is_the_existing_tool():
    cfg = compose("model.epochs=3", "model.iso=true", "seed=2")
    cmd = run.plan(cfg, Path("/run"))[0]
    assert cmd[1:3] == ["tools/contrast.py", "train"]
    assert cmd[3] == "/var/tmp/casmi_base/in/evx_comp/train.parquet"
    assert cmd[4] == "/home/yuma/kg/casmi/work/contrast/contrast_evx_s2"
    assert cmd[5:] == ["--epochs", "3", "--seed", "2", "--iso"]


def test_the_evaluation_command_is_the_existing_script():
    cfg = compose("eval=ct_decomp", "eval.sets=[np3,b1n]")
    cmd = run.plan(cfg, Path("/run"))[1]
    assert cmd[1] == "exp/2026-11-28/ct_decomp.py"
    assert cmd[3:] == ["contrast_evx_s0", "np3,b1n"]
    cfg = compose("+exp=arms_v4", "eval.compute=[b1n]", "eval.tag=ma5")
    assert run.plan(cfg, Path("/run")) == [
        [sys.executable, "exp/2026-11-28/arms_p5.py", "ma5", "b1n"]
    ]
    assert run.plan(compose("+exp=arms_v4"), Path("/run")) == []


def test_smoke_data_is_cut_inside_the_run_directory(tmp_path):
    src = tmp_path / "t.parquet"
    pd.DataFrame({"a": range(50), "b": list("xy") * 25}).to_parquet(src)
    out = run.head_rows(src, 10, tmp_path / "run")
    assert out.parent == tmp_path / "run"
    assert pd.read_parquet(out).a.tolist() == list(range(10))


@pytest.mark.parametrize("bad", ["../x", "a b", "a;b", "", "-x"])
def test_names_are_plain(bad):
    cfg = compose(f"name='{bad}'")
    with pytest.raises(ValueError):
        run.plan(cfg, Path("/run"))


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    n = 400
    rows = {
        "cv": [("cv2a", "b1n", "np3")[i % 3] for i in range(n)],
        "set": [SETS[i % 5] for i in range(n)],
        "rr_base": rng.choice([0, 0.5, 1], n),
    }
    t = pd.DataFrame(rows)
    t["rr_new"] = np.clip(t.rr_base + rng.choice([0, 0, 0.5], n), 0, 1)
    return t


def test_metrics_match_pandas_and_the_v4_tool(table):
    m = score.metrics(table, "rr_new", "rr_base")
    d = table.rr_new - table.rr_base
    assert m["mrr/b1n"] == pytest.approx(
        table.rr_new[table.cv == "b1n"].mean()
    )
    assert m["mrr_np_examples"] == pytest.approx(
        table.rr_new[table.set == "A1"].mean()
    )
    assert m["delta/np3"] == pytest.approx(d[table.cv == "np3"].mean())
    n = (table.cv == "np3").sum()
    sd = d[table.cv == "np3"].std(ddof=0) / np.sqrt(n)
    assert m["se/np3"] == pytest.approx(sd, rel=0.15)
    assert m["up/np3"] == (d[table.cv == "np3"] > 0).sum()
    sys.path.insert(0, str(REPO / "exp/2026-11-28"))
    import auto_report

    want = auto_report.v4(
        d.to_numpy(), table.set.to_numpy(), np.random.default_rng(0)
    )
    assert m["v4_delta"] == pytest.approx(want[0])
    assert m["v4_se"] == pytest.approx(want[1])
    assert m["n_molecules"] == 400
    assert m == score.metrics(table, "rr_new", "rr_base")


def test_metrics_without_a_reference(table):
    m = score.metrics(table, "rr_new")
    assert "mrr/b1n" in m and not [k for k in m if k.startswith("delta")]
    with pytest.raises(KeyError):
        score.metrics(table, "rr_nothing")


def test_arm_tables_are_read_from_their_set_files(table, tmp_path):
    for cv, t in table.groupby("cv"):
        t.to_parquet(tmp_path / f"armsp5_ma9_{cv}.parquet")
    table.to_parquet(tmp_path / "armsp5_ma9.parquet")
    table.to_parquet(tmp_path / "armsp5_ma95_b1n.parquet")
    got = score.load_arms("ma9", tmp_path)
    assert len(got) == len(table)
    with pytest.raises(FileNotFoundError):
        score.load_arms("zz", tmp_path)


def record(**kw):
    base = dict(
        name="r1",
        experiment="t",
        params={"model": {"epochs": 3}, "steps": ["train"]},
        metrics={"mrr/b1n": 0.5, "v4_delta": 0.01},
        tags={"note": "x"},
        files=[],
    )
    return track.make(**{**base, **kw})


def test_a_record_holds_config_git_and_metrics():
    r = record()
    assert r["params"]["model.epochs"] == "3"
    assert r["params"]["steps"] == "['train']"
    assert set(r["tags"]) >= {"git_commit", "git_dirty", "host", "note"}
    assert r["id"] and r["metrics"]["mrr/b1n"] == 0.5
    assert json.loads(json.dumps(r)) == r


@pytest.mark.parametrize("key", ["api_key", "token", "x.password", "secret"])
def test_secrets_are_refused(key):
    with pytest.raises(ValueError):
        record(params={key: "v"})


def test_not_finite_metrics_are_left_out():
    r = record(metrics={"a": float("nan"), "b": 1.0, "c": float("inf")})
    assert r["metrics"] == {"b": 1.0}
    assert r["tags"]["metrics_left_out"] == "a,c"


def test_big_files_are_recorded_by_place_and_hash(tmp_path):
    small, big = tmp_path / "s.txt", tmp_path / "b.bin"
    small.write_text("hi")
    big.write_bytes(b"x" * 2000)
    r = record(files=[small, big], limit=1000)
    assert r["files"] == [str(small)]
    assert r["tags"]["big/b.bin"].startswith(str(big) + " sha256 ")


def test_pending_records_are_written_whole(tmp_path):
    f = track.save_pending(record(), tmp_path / "p")
    assert json.loads(f.read_text())["name"] == "r1"
    assert [x.suffix for x in (tmp_path / "p").iterdir()] == [".json"]


def test_mlflow_gets_each_record_once(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    r = record()
    track.save_pending(r, tmp_path / "p")
    (tmp_path / "p/broken.json").write_text("{")
    assert track.sync(tmp_path / "p", tmp_path / "m") == (1, 0, 1)
    assert track.sync(tmp_path / "p", tmp_path / "m") == (0, 1, 1)
    track.store(r, tmp_path / "m")
    client = mlflow.MlflowClient(track.uri(tmp_path / "m"))
    exp = client.get_experiment_by_name("t")
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.metrics["v4_delta"] == 0.01
    assert runs[0].data.params["model.epochs"] == "3"
    assert runs[0].data.tags["record_id"] == r["id"]
    assert exp.artifact_location.startswith(f"file://{tmp_path}")
    assert (tmp_path / "m/mlflow.db").exists()


def test_telemetry_is_off_before_mlflow_loads():
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "from casmi import track; import os; "
        "print(os.environ['MLFLOW_DISABLE_TELEMETRY'], "
        "os.environ['DO_NOT_TRACK'], 'mlflow' in sys.modules)"
    )
    env = {k: v for k, v in os.environ.items() if "TELEM" not in k}
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO,
        env=env,
    )
    assert out.stdout.split() == ["true", "true", "False"], out.stderr


def test_without_mlflow_the_record_waits_in_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(track, "have_mlflow", lambda: False)
    where = track.save(record(), tmp_path / "p", tmp_path / "m")
    assert where.parent == tmp_path / "p"
    assert not (tmp_path / "m").exists()


def test_run_executes_the_plan_and_records_it(tmp_path, monkeypatch, table):
    oof = tmp_path / "oof"
    oof.mkdir()
    table.to_parquet(oof / "armsp5_ma9_x.parquet")
    cfg = compose(
        "+exp=arms_v4", "eval.tag=ma9", "eval.arms=[rr_new]", "name=try"
    )
    r = run.execute(cfg, tmp_path / "run", oof=oof)
    assert r["name"] == "try" and "v4_delta" in r["metrics"]
    assert r["tags"]["status"] == "ok"
    assert r["tags"]["arm"] == "rr_new"


def test_a_failing_step_is_recorded_and_returned(tmp_path, monkeypatch):
    cfg = compose("+exp=contrast_smoke", "name=bad")
    bad = [[sys.executable, "-c", "raise SystemExit(3)"]]
    monkeypatch.setattr(run, "plan", lambda *a: bad)
    r = run.execute(cfg, tmp_path / "run", oof=tmp_path)
    assert r["tags"]["status"] == "failed"
    assert r["tags"]["failed_step"].startswith("0")
    assert not [k for k in r["metrics"] if k.startswith("mrr")]


def dock(**env):
    r = subprocess.run(
        ["bash", "tools/dock.sh", "run", "echo", "hi"],
        capture_output=True,
        text=True,
        cwd=REPO,
        env=dict(os.environ, DOCK_DRY="1", **env),
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_dock_opens_a_port_only_when_asked_and_only_on_loopback():
    plain = dock()
    assert "-p" not in plain
    out = dock(DOCK_PORT="5000")
    i = out.index("-p")
    assert out[i + 1] == "127.0.0.1:5000:5000"
    assert out[:i] + out[i + 2 :] == plain
    assert dock(DOCK_PORT="5000 -v /:/x") == plain
    assert dock(DOCK_PORT="80") == plain


def test_the_feeder_sends_src_and_conf():
    sys.path.insert(0, str(REPO / "tools"))
    import casmi_feed

    cmds = casmi_feed.code_sync(REPO, "ssh -x")
    assert [c[-1] for c in cmds] == ["dlbox:casmi/"] * 2
    assert [Path(c[-2]).name for c in cmds] == ["src", "conf"]
    for c in cmds:
        assert c[0] == "rsync" and "--no-links" in c
        assert "--delete" not in c and "__pycache__" in c
        assert not c[-2].endswith("/")


def test_hrun_uses_the_machines_python(tmp_path):
    fake = tmp_path / "py"
    fake.write_text('#!/bin/bash\necho "$PYTHONPATH|$*"\n')
    fake.chmod(0o755)
    r = subprocess.run(
        ["bash", str(REPO / "tools/hrun.sh"), "data=evx", "seed=1"],
        capture_output=True,
        text=True,
        env={"PATH": os.environ["PATH"], "PY": str(fake), "PYTHONPATH": "/a"},
    )
    path, args = r.stdout.strip().split("|")
    assert path == f"{REPO}/src:/a"
    assert args == "src/casmi/run.py data=evx seed=1"


def test_make_targets_of_phase_3():
    make = subprocess.run(["sh", "-c", "command -v make"])
    if make.returncode:
        pytest.skip("make is not in this image")

    def out(*a):
        return subprocess.run(
            ["make", "-n", *a], capture_output=True, text=True, cwd=REPO
        ).stdout

    assert "src/casmi/run.py +exp=abc seed=3" in out(
        "train", "EXP=abc", "ARGS=seed=3"
    )
    ui = out("mlflow-ui")  # 11-30: the page is tools/mlflow_up.sh's container
    assert "tools/mlflow_up.sh up" in ui
    up = (REPO / "tools/mlflow_up.sh").read_text()
    assert "MLFLOW_DISABLE_TELEMETRY=true" in up and "127.0.0.1:5000:5000" in up
    assert "MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false" in up  # 12-04: pids
    assert "casmi.track sync" in out("mlflow-sync")
    assert "ssh -N -L" in out("dlbox-tunnel")
