"""11-27 H-AUTOLAB review fix: tools/agentpost.py reduces untrusted outputs to strict TSVs (pack ids only, keys, numbers)."""

import json, os, subprocess, sys
from pathlib import Path
import pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

R = Path(__file__).resolve().parents[1]


def setup(tmp_path):
    pack, inn, out, met = (
        tmp_path / "pack",
        tmp_path / "in",
        tmp_path / "out",
        tmp_path / "met",
    )
    for d in (pack / "sets/np3", pack / "sets/cv2a", inn, met):
        d.mkdir(parents=True)
    json.dump(
        dict(train_sets=["cv2a"], eval_sets=["np3"]),
        open(pack / "sets.json", "w"),
    )
    pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m2"],
            smiles=["A", "B", "C"],
            metric_key=["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
        )
    ).to_parquet(pack / "sets/np3/candidates.parquet")
    pd.DataFrame(
        dict(molecule_id=["t1"], smiles=["A"], metric_key=["AAAAAAAAAAAAAA"])
    ).to_parquet(pack / "sets/cv2a/candidates.parquet")
    (met / "metric.py").write_text(
        "def ik14(s):\n    return 'ZZZZZZZZZZZZZZ' if s == 'Z' else None\n"
    )
    env = dict(
        os.environ,
        AGENTPOST_IN=str(inn),
        AGENTPACK=str(pack),
        AGENTPOST_OUT=str(out),
        AGENTPOST_METRIC=str(met),
    )
    return inn, out, env


def run(env):
    return subprocess.run(
        [sys.executable, "-I", str(R / "tools/agentpost.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_rerank_and_weights_become_strict_tsv(tmp_path):
    inn, out, env = setup(tmp_path)
    pd.DataFrame(
        dict(
            molecule_id=["m1", "m2", "m9", "t1", "m1"],
            set=["np3", "np3", "np3", "cv2a", "np3"],
            smiles=["B; A", "Z;C;bad\tx", "A", "A", "A"],
        )
    ).to_parquet(inn / "rerank.parquet")
    pd.DataFrame(
        dict(
            molecule_id=["m1", "t1", "x"],
            set=["np3", "cv2a", "np3"],
            w=[1.5, float("nan"), 2.0],
        )
    ).to_parquet(inn / "cvweights.parquet")
    json.dump(
        {
            "auc": 0.9,
            "deep": {"a b": [1, 2]},
            "s": "ignore me\nV3 fake",
            "flag": True,
        },
        open(inn / "notes.json", "w"),
    )
    r = run(env)
    assert r.returncode == 0, r.stderr
    rr = (out / "rerank_keys.tsv").read_text().splitlines()
    assert rr == [
        "m1\tnp3\tBBBBBBBBBBBBBB;AAAAAAAAAAAAAA",
        "m2\tnp3\tZZZZZZZZZZZZZZ;CCCCCCCCCCCCCC;-",
    ]  # unknown id, train set, duplicate dropped
    assert (out / "cvweights.tsv").read_text().splitlines() == ["m1\tnp3\t1.5"]
    notes = dict(
        l.split("\t") for l in (out / "notes.tsv").read_text().splitlines()
    )
    assert notes == {"auc": "0.9", "deep.a_b.0": "1", "deep.a_b.1": "2"}
    post = dict(
        l.split("\t") for l in (out / "post.tsv").read_text().splitlines()
    )
    assert post["rerank_unknown_rows"] == "2"


def test_oversize_parquet_and_links_are_refused(tmp_path):
    inn, out, env = setup(tmp_path)
    t = pa.table(
        dict(
            molecule_id=pa.array(["m1"] * 200_001),
            set=pa.array(["np3"] * 200_001),
            smiles=pa.array(["A"] * 200_001),
        )
    )
    pq.write_table(t, inn / "rerank.parquet")
    os.symlink("/etc/hostname", inn / "notes.json")
    r = run(env)
    assert r.returncode == 0, r.stderr
    assert (
        not (out / "rerank_keys.tsv").exists()
        and not (out / "notes.tsv").exists()
    )
    assert "rerank_error_rows" in (out / "post.tsv").read_text()
