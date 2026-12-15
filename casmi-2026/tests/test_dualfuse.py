"""12-06 H-P5FUSE / H-RAWFUSE: tools/dualfuse.py (two chains in one notebook)."""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]

import dualfuse as D  # noqa: E402


def key(s):
    """A toy key: the upper case, 'bad' cannot be parsed."""
    return None if s.startswith("bad") else s.upper()


def sub(rows):
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def test_the_fusion_is_the_cv_fusion_on_keys():
    from casmi import allnb

    a = sub([("m1", "a;b;c;d;e"), ("m2", "x;y")])
    b = sub([("m1", "d;q;a;bad1"), ("m2", "z;x")])
    for k, w in ((1, 0.4), (5, 0.8), (20, 1.6)):
        out = D.fuse_sub(a, b, k, w, key=key)
        cv = allnb.fuse({"m1": list("ABCDE"), "m2": list("XY")},
                        {"m1": ["D", "Q", "A", None], "m2": ["Z", "X"]}, k, w)
        got = {m: [s.upper() for s in g.split(";")]
               for m, g in zip(out.molecule_id, out.smiles)}
        assert got == cv, (k, w)


def test_a_keeps_its_order_ids_and_spelling_and_lists_stay_at_25():
    a = sub([("m2", "a;A;bad;b"), ("m1", ";".join(f"s{i}" for i in range(30))),
             ("m3", "bad;bad2")])
    b = sub([("m2", "B;c"), ("m9", "q")])
    out = D.fuse_sub(a, b, 1, 0.4, key=key)
    assert list(out.molecule_id) == ["m2", "m1", "m3"]
    g = out.smiles.tolist()
    assert g[0].split(";")[:2] == ["a", "b"]  # "A" is a repeat of "a", bad is dropped
    assert "B" not in g[0].split(";") and "c" in g[0].split(";")
    assert len(g[1].split(";")) == 25
    assert g[2] == "bad;bad2"  # nothing parseable in A: A as it was


def test_ik14_is_the_metric_key():
    import metric

    for s in ("CC(=O)O", "OC(C)=O", "C/C=C/C", "Oc1ccccn1", "O=c1cccc[nH]1",
              "not a smiles"):
        assert D.ik14(s) == metric.ik14(s)
    assert D.ik14("Oc1ccccn1") == D.ik14("O=c1cccc[nH]1")


def test_wipe_removes_everything_without_following_links(tmp_path):
    out = tmp_path / "outside"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    w = tmp_path / "w"
    (w / "d/e").mkdir(parents=True)
    (w / "d/e/f.txt").write_text("x")
    (w / "g.csv").write_text("x")
    os.symlink(out, w / "link")
    os.symlink(out / "keep.txt", w / "flink")
    D.wipe_dir(w)
    assert w.is_dir() and not list(w.iterdir())
    assert (out / "keep.txt").read_text() == "x"


def test_a_run_past_its_time_is_killed_with_its_children(tmp_path):
    t = time.time()
    flag = tmp_path / "child_alive"
    (tmp_path / "grandchild.py").write_text(
        f"import time\ntime.sleep(4)\nopen({str(flag)!r}, 'w').write('x')\n")
    (tmp_path / "child.py").write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(tmp_path / 'grandchild.py')!r}])\n"
        "time.sleep(60)\n")
    rc = D.run_cmd([sys.executable, str(tmp_path / "child.py")], tmp_path, 1,
                   tmp_path / "log")
    assert rc == "timeout" and time.time() - t < 10
    time.sleep(5)
    assert not flag.exists()  # the grandchild died with the group
    assert D.run_cmd([sys.executable, "-c", "pass"], tmp_path, 30,
                     tmp_path / "log") == 0


def make_runner(rows=None, fail=False, seen=None):
    def run(nb, work, timeout_s, log):
        if seen is not None:
            seen.append((sorted(p.name for p in Path(work).iterdir()), timeout_s))
        if fail:
            raise RuntimeError("b broke")
        if rows is not None:
            sub(rows).to_csv(Path(work) / "submission.csv", index=False)
        return 0
    return run


@pytest.fixture
def work(tmp_path):
    w = tmp_path / "working"
    w.mkdir()
    sub([("m1", "a;b;c"), ("m2", "x;y")]).to_csv(w / "submission.csv",
                                                 index=False)
    (w / "leftover.parquet").write_text("x")
    (tmp_path / "b.ipynb").write_text("{}")
    return w


def read(w):
    return pd.read_csv(w / "submission.csv").smiles.tolist()


def test_dual_fuses_when_b_finishes(work, tmp_path):
    seen = []
    r = D.dual(work, tmp_path / "b.ipynb", 1, 0.4, tmp=tmp_path / "t",
               elapsed=lambda: 3600.0, key=key,
               runner=make_runner([("m1", "q;a"), ("m2", "y")], seen=seen))
    assert r.startswith("fused")
    assert read(work) == ["a;b;q;c", "x;y"]
    assert seen[0][0] == []  # B started in an empty working directory
    assert seen[0][1] == pytest.approx(32400 - 2400 - 3600)
    assert (work / "submission_a.csv").exists()
    assert (work / "submission_b.csv").exists()
    assert (work / "own_dual_status.txt").read_text().startswith("fused")


@pytest.mark.parametrize("runner,why", [
    (make_runner(fail=True), "b failed"),
    (make_runner(rows=None), "b failed"),
    (make_runner([("m7", "q")]), "b failed"),
])
def test_dual_falls_back_to_a_on_any_trouble(work, tmp_path, runner, why):
    r = D.dual(work, tmp_path / "b.ipynb", 1, 0.4, tmp=tmp_path / "t",
               elapsed=lambda: 3600.0, key=key, runner=runner)
    assert r.startswith(why)
    assert read(work) == ["a;b;c", "x;y"]
    assert (work / "own_dual_status.txt").read_text().startswith(why)


def test_dual_skips_b_without_time(work, tmp_path):
    seen = []
    r = D.dual(work, tmp_path / "b.ipynb", 1, 0.4, tmp=tmp_path / "t",
               elapsed=lambda: 32400 - 2400 - 1800.0, key=key,
               runner=make_runner([("m1", "q")], seen=seen))
    assert r.startswith("skipped") and not seen
    assert read(work) == ["a;b;c", "x;y"]
    assert (work / "leftover.parquet").exists()  # nothing was wiped


def test_dual_without_a_list_changes_nothing(tmp_path):
    w = tmp_path / "w"
    w.mkdir()
    r = D.dual(w, tmp_path / "b.ipynb", 1, 0.4, tmp=tmp_path / "t",
               elapsed=lambda: 0.0, key=key, runner=make_runner([("m1", "q")]))
    assert r.startswith("skipped") and not (w / "submission.csv").exists()
