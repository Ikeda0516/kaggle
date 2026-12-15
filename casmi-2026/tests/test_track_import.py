"""The importer of finished results into MLflow (track_import.py)."""

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from casmi import track, track_import  # noqa: E402  (src layout)


def lab(root):
    d = root / "t000001_r0"
    d.mkdir(parents=True)
    r = dict(
        kind="train",
        tune=0.01,
        seconds=100,
        steps=8000,
        number=1,
        rung=0,
        seed=0,
        parameters=10,
        task=dict(model=dict(d=192, loss="mrr", lr=1e-3)),
        p5=dict(tune=0.01, hold=0.02, se=0.001, lam=0.3),
        base=dict(tune=0.02, hold=0.03, clean_hold=float("nan")),
        hist=[0.1, 0.2],
    )
    (d / "result.json").write_text(json.dumps(r))
    (root / "t000002_r0").mkdir()
    (root / "t000003_r0").mkdir()
    (root / "t000003_r0/result.json").write_text("{")
    return root


def test_a_ranklab_run_becomes_one_record(tmp_path):
    out = track_import.ranklab(lab(tmp_path))
    assert len(out) == 1
    r = out[0]
    assert r["experiment"] == "ranklab" and r["name"] == "t000001_r0"
    assert r["params"]["model.loss"] == "mrr"
    assert r["params"]["rung"] == "0"
    assert r["metrics"]["tune"] == 0.01
    assert r["metrics"]["p5.hold"] == 0.02
    assert "base.clean_hold" not in r["metrics"]
    assert r["tags"]["kind"] == "train"


def test_the_record_of_a_run_is_always_the_same(tmp_path):
    a = track_import.ranklab(lab(tmp_path))[0]
    b = track_import.ranklab(tmp_path)[0]
    assert a == b and len(a["id"]) == 32


def test_the_tables(tmp_path):
    f = tmp_path / "autojudge.tsv"
    f.write_text(
        "when\ttag\tref\trule\tA\tC\tB\td\tse\tmu\tdB\tdC\tadopt\n"
        "11-17 19:23\tft\tbase\tC\t0.6\t0.3\t0.7\t0.1\t0.2\t0.0\t0\t\tTrue\n"
        "broken line\n"
    )
    out = track_import.autojudge(f)
    assert len(out) == 1 and out[0]["metrics"]["A"] == 0.6
    assert out[0]["tags"]["adopt"] == "True"
    g = tmp_path / "allnb.tsv"
    g.write_text(
        "id\tref\tset\tstatus\tn\tmrr\tbase\tdiff\tse\trescued\tleak\n"
        "a001\tu/x\tnp2b2f\tok\t70\t0.5\t0.6\t0.01\t0.005\t2\tno\n"
        "a002\tu/y\tnp2b2f\ttime\t\t\t\t\t\t\tno\n"
    )
    out = track_import.screening(g)
    assert [r["name"] for r in out] == ["a001@np2b2f", "a002@np2b2f"]
    assert out[0]["metrics"]["diff"] == 0.01
    assert out[1]["tags"]["status"] == "time" and not out[1]["metrics"]


def test_missing_tables_give_nothing(tmp_path):
    assert track_import.autojudge(tmp_path / "no.tsv") == []
    assert track_import.screening(tmp_path / "no.tsv") == []
    assert track_import.ranklab(tmp_path / "no") == []


def test_into_mlflow_once(tmp_path):
    pytest.importorskip("mlflow")
    out = track_import.ranklab(lab(tmp_path / "runs"))
    assert track_import.take(out, tmp_path / "ml") == (1, 0)
    assert track_import.take(out, tmp_path / "ml") == (0, 1)
    import mlflow

    c = mlflow.MlflowClient(track.uri(tmp_path / "ml"))
    e = c.get_experiment_by_name("ranklab")
    run = c.search_runs([e.experiment_id])[0]
    assert run.data.metrics["tune"] == 0.01
    assert run.data.params["model.loss"] == "mrr"
