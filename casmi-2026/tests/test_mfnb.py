"""12-08 H-MULTIFAM notebook (PLAN.md, EXP-168): tests of tools/mfnb.py and exp/2026-12-08/mfrun.py."""

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "exp/2026-12-08", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mfnb  # noqa: E402
import mfrun  # noqa: E402
import multifam as MF  # noqa: E402

NAMES, CELLS = ["T5", "T", "T_c10", "T_c13"], [10, 13]


def toy_table(path, fams=("linear", "ert"), n=40, seed=0, zref="same"):
    """A training table with the columns the notebook will build (names NAMES) and the reference rows: the table itself, with
    the z of the same families ("same"), or random z ("random")."""
    rng = np.random.default_rng(seed)
    rows, lists = [], {v: {} for v in NAMES}
    for i in range(n):
        pool = [f"K{i}_{j}" for j in range(12)]
        ans = pool[0]
        rows.append(("s", f"m{i}", "", ans))
        for v in NAMES:
            perm = [str(x) for x in rng.permutation(pool)]
            if rng.random() < 0.7:
                perm.remove(ans)
                perm.insert(int(rng.integers(0, 3)), ans)
            lists[v][("s", f"m{i}")] = perm[:8]
    d = MF.build(rows, lists, NAMES, "T5")
    sc = [MF.run_family(f, d["X"], d["y"], d["gid"], d["X"], d["cols"], "cpu").get("scores") for f in fams]
    zh = MF.zmean([s for s in sc if s is not None], d["gid"]) if zref == "same" else rng.normal(size=len(d["y"]))
    np.savez_compressed(path, X=d["X"], y=d["y"], gid=d["gid"], cols=np.array(d["cols"]), names=np.array(NAMES),
                        cells=np.array(CELLS, np.int64), base="T5", report="T", tag="T", families=np.array(fams),
                        Xh=d["X"], gh=d["gid"], bh=d["brank"], zh=zh, device="cpu")


def toy_work(w):
    """n523's working folder: submission.csv, neural_ours.parquet, two snapshots."""
    w.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(molecule_id=["m1", "m2", "m3"],
                      smiles=["CCO;CCCO;CCCCO;c1ccccc1", "CCN;NCC;CCCN;OCCO", "C1CCCCC1;bad_smiles;CCCl"])
                 ).to_csv(w / "submission.csv", index=False)
    ours = [("m1", x) for x in ("CCO", "CCCCO", "c1ccccc1", "CC(=O)O")] + \
        [("m2", x) for x in ("CCN", "NCC", "CCCN", "OCCO")] + [("m3", x) for x in ("C1CCCCC1", "CCCl")]
    pd.DataFrame(ours, columns=["molecule_id", "smiles"]).to_parquet(w / "neural_ours.parquet")
    pd.DataFrame(dict(molecule_id=["m1", "m2", "m3"], smiles=["CCCCO;CCO", "CCCN;CCN", "CCCl;C1CCCCC1"])
                 ).to_csv(w / "snap_c10.csv", index=False)
    (w / "snap_c13.csv").write_text((w / "submission.csv").read_text())


def toy_bundle(d, fams=("linear", "ert"), zref="same", **kw):
    d.mkdir(parents=True, exist_ok=True)
    toy_table(d / "t.npz", fams, zref=zref)
    return mfnb.bundle(d / "t.npz", None, d / "bundle", ",".join(fams), rdkit="", **kw)


def to_input(tmp_path):
    (tmp_path / "in/ds").mkdir(parents=True)
    for f in (tmp_path / "bundle").iterdir():
        (tmp_path / "in/ds" / f.name).write_bytes(f.read_bytes())


def test_parse_as_the_screening():
    assert mfrun.parse("a; b;;c ") == ["a", "b", "c"]
    assert mfrun.parse(";".join(str(i) for i in range(30))) == [str(i) for i in range(25)]
    assert mfrun.parse("") == []


def test_wheel_fits():
    assert mfrun.wheel_fits("xgboost-3.4.1-py3-none-manylinux_2_28_x86_64.whl")
    assert mfrun.wheel_fits("rgf_python-3.12.0-py3-none-manylinux1_x86_64.whl")
    assert mfrun.wheel_fits("catboost-1.2.10-cp312-cp312-manylinux2014_x86_64.whl", tag="cp312")
    assert not mfrun.wheel_fits("catboost-1.2.10-cp312-cp312-manylinux2014_x86_64.whl", tag="cp313")
    assert not mfrun.wheel_fits("odd.whl")


def test_top1_and_agreement():
    gid = np.array([0, 0, 0, 1, 1])
    br = np.array([1, 2, 3, 1, 2])
    assert mfrun.top1([0.1, 0.5, 0.5, 0.0, 0.0], gid, br) == {0: 1, 1: 3}  # ties: the base's order
    assert mfrun.agreement([0.1, 0.5, 0.2, 1.0, 0.0], [0.1, 0.5, 0.2, 0.0, 1.0], gid, br) == 0.5


def test_keys_pool_path_matches_the_serial_one():
    smi = [("C" * (i % 9 + 1)) + "O" * (i // 9 % 3) + "N" * (i // 27) for i in range(260)] + ["bad_smiles"]
    a = mfrun.keys_of(smi, procs=1)
    b = mfrun.keys_of(smi, procs=2)
    assert a == b and a["bad_smiles"] is None and len(set(smi)) == len(a)


def test_bundle_mark(tmp_path):
    m = toy_bundle(tmp_path)
    assert m["names"] == NAMES and m["cells"] == CELLS and m["families"] == ["linear", "ert"] and m["min_ok"] == 2
    assert m["npz_sha256"] == mfnb.sha256(tmp_path / "bundle/mf_train.npz") and m["min_agree"] == 0.95
    assert m["code_sha256"] == mfnb.code_hashes() and set(m["code_sha256"]) == set(mfnb.CODE)


def test_run_end_to_end_keeps_p5_drops_unreadable_and_repeats(tmp_path):
    toy_bundle(tmp_path)
    toy_work(tmp_path / "w")
    st = mfrun.run(tmp_path / "bundle", tmp_path / "w", tmp_path / "out", "cpu", procs=1)
    assert st["families_ok"] == ["linear", "ert"] and st["molecules"] == 3 and st["agree"] == 1.0
    assert st["snapshots"] == {"c10": 10, "c13": 13} and "rdkit" in st["versions"]
    a = pd.read_csv(tmp_path / "w/submission.csv", dtype=str, keep_default_na=False)
    b = pd.read_csv(tmp_path / "out/submission.csv", dtype=str, keep_default_na=False)
    assert list(a.columns) == list(b.columns) and list(a.molecule_id) == list(b.molecule_id)
    lists = {m: s.split(";") for m, s in zip(b.molecule_id, b.smiles, strict=True)}
    assert lists["m1"][1] == "CCCO"  # the P5 candidate (absent from neural_ours) keeps its place
    assert "bad_smiles" not in lists["m3"] and set(lists["m3"]) == {"C1CCCCC1", "CCCl"}
    assert sorted(lists["m2"]) == sorted(["CCN", "CCCN", "OCCO"])  # CCN and NCC are one key: one guess, n523's SMILES
    assert all(1 <= len(v) <= 25 and len(set(v)) == len(v) for v in lists.values())
    assert (tmp_path / "w/submission.csv").read_text() == a.to_csv(index=False)  # the working folder is not written
    assert json.loads((tmp_path / "out/mf_status.json").read_text())["molecules"] == 3


def test_run_refuses_a_changed_table(tmp_path):
    toy_bundle(tmp_path)
    toy_work(tmp_path / "w")
    toy_table(tmp_path / "bundle/mf_train.npz", seed=1)
    with pytest.raises(RuntimeError, match="training table"):
        mfrun.run(tmp_path / "bundle", tmp_path / "w", tmp_path / "out", "cpu", procs=1)


def test_run_needs_enough_families(tmp_path):
    toy_bundle(tmp_path, fams=("linear", "nosuchfamily"))
    toy_work(tmp_path / "w")
    with pytest.raises(RuntimeError, match="families ran"):
        mfrun.run(tmp_path / "bundle", tmp_path / "w", tmp_path / "out", "cpu", procs=1)


def test_run_refuses_when_the_ensemble_here_is_not_the_box_one(tmp_path):
    toy_bundle(tmp_path, zref="random")
    toy_work(tmp_path / "w")
    with pytest.raises(RuntimeError, match="agrees with the box"):
        mfrun.run(tmp_path / "bundle", tmp_path / "w", tmp_path / "out", "cpu", procs=1)


def test_run_refuses_another_rdkit(tmp_path):
    toy_table(tmp_path / "t.npz")
    mfnb.bundle(tmp_path / "t.npz", None, tmp_path / "bundle", "linear,ert", rdkit="1999.01.1")
    toy_work(tmp_path / "w")
    with pytest.raises(RuntimeError, match="RDKit"):
        mfrun.run(tmp_path / "bundle", tmp_path / "w", tmp_path / "out", "cpu", procs=1)


def test_selftest(tmp_path):
    toy_bundle(tmp_path)
    st = mfrun.selftest(tmp_path / "bundle", tmp_path / "self")
    assert st["ok"] and st["agree"] == 1.0 and st["families_ok"] == ["linear", "ert"]
    toy_bundle(tmp_path / "r", zref="random")
    st = mfrun.selftest(tmp_path / "r/bundle", tmp_path / "self2")
    assert not st["ok"] and "agrees with the box" in st["error"]


def _exec_cell(src):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "cell", "exec"), {"__name__": "__main__"})
    return buf.getvalue()


def _cell(tmp_path):
    return mfnb.cell(working=str(tmp_path / "w"), input_root=str(tmp_path / "in"), scratch=str(tmp_path / "s"))


def test_cell_without_bundle_leaves_n523(tmp_path):
    toy_work(tmp_path / "w")
    before = (tmp_path / "w/submission.csv").read_text()
    (tmp_path / "in").mkdir()
    out = _exec_cell(_cell(tmp_path))
    assert "multifam skipped" in out and "no casmi-mf bundle" in out
    assert (tmp_path / "w/submission.csv").read_text() == before


def test_cell_replaces_after_checks(tmp_path):
    toy_bundle(tmp_path)
    to_input(tmp_path)
    toy_work(tmp_path / "w")
    before = (tmp_path / "w/submission.csv").read_text()
    out = _exec_cell(_cell(tmp_path))
    assert "re-ranked by the H-MULTIFAM ensemble" in out, out[-2000:]
    assert (tmp_path / "w/submission_n523.csv").read_text() == before
    st = json.loads((tmp_path / "w/mf_status.json").read_text())
    assert st["families_ok"] == ["linear", "ert"] and st["agree"] == 1.0
    b = pd.read_csv(tmp_path / "w/submission.csv", dtype=str, keep_default_na=False)
    assert b.smiles.str.split(";").str[1].tolist()[0] == "CCCO"


def test_cell_puts_n523_back_when_the_run_fails(tmp_path):
    toy_bundle(tmp_path)
    to_input(tmp_path)
    toy_table(tmp_path / "in/ds/mf_train.npz", seed=2)  # no longer the mark's table
    toy_work(tmp_path / "w")
    before = (tmp_path / "w/submission.csv").read_text()
    out = _exec_cell(_cell(tmp_path))
    assert "multifam skipped" in out and "mfrun rc" in out
    assert (tmp_path / "w/submission.csv").read_text() == before


def test_cell_refuses_code_that_is_not_the_bundle_one(tmp_path):
    toy_bundle(tmp_path)
    to_input(tmp_path)
    m = json.loads((tmp_path / "in/ds" / mfnb.MARK).read_text())
    m["code_sha256"]["mfrun.py"] = "0" * 64
    (tmp_path / "in/ds" / mfnb.MARK).write_text(json.dumps(m))
    toy_work(tmp_path / "w")
    before = (tmp_path / "w/submission.csv").read_text()
    out = _exec_cell(_cell(tmp_path))
    assert "multifam skipped" in out and "embedded code" in out
    assert (tmp_path / "w/submission.csv").read_text() == before


def test_cell_runs_the_selftest_when_the_chain_left_no_files(tmp_path):
    toy_bundle(tmp_path)
    to_input(tmp_path)
    toy_work(tmp_path / "w")
    (tmp_path / "w/neural_ours.parquet").unlink()
    before = (tmp_path / "w/submission.csv").read_text()
    out = _exec_cell(_cell(tmp_path))
    assert "multifam selftest rc 0" in out and "no chain files" in out
    st = json.loads((tmp_path / "w/mf_selftest.json").read_text())
    assert st["ok"] and st["families_ok"] == ["linear", "ert"] and st["agree"] == 1.0
    assert (tmp_path / "w/submission.csv").read_text() == before


def test_build_appends_one_cell_and_checks_the_mark(tmp_path):
    compile(mfnb.cell(), "cell", "exec")
    base = tmp_path / "base"
    base.mkdir()
    nb = dict(cells=[dict(cell_type="code", source="x = 1", metadata={}, outputs=[], execution_count=None)],
              metadata={}, nbformat=4, nbformat_minor=5)
    (base / "a.ipynb").write_text(json.dumps(nb))
    (base / "kernel-metadata.json").write_text(json.dumps(dict(id="someone/a", dataset_sources=["x/y"], enable_gpu=True,
                                                                 docker_image="img", is_private=False)))
    toy_bundle(tmp_path)
    assert mfnb.build(base, tmp_path / "out", "casmi-own-n523-mf", "ikeda0516/casmi-mf",
                      mark=tmp_path / "bundle" / mfnb.MARK) == 2
    meta = json.loads((tmp_path / "out/kernel-metadata.json").read_text())
    assert meta["id"] == "ikeda0516/casmi-own-n523-mf" and meta["is_private"] and not meta["enable_internet"]
    assert meta["dataset_sources"] == ["x/y", "ikeda0516/casmi-mf"] and meta["docker_image"] == "img"
    got = json.loads((tmp_path / "out/casmi-own-n523-mf.ipynb").read_text())
    assert got["cells"][0]["source"] == "x = 1" and "H-MULTIFAM" in got["cells"][1]["source"]
    m = json.loads((tmp_path / "bundle" / mfnb.MARK).read_text())
    m["code_sha256"]["metric.py"] = "x"
    (tmp_path / "bundle" / mfnb.MARK).write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="re-bundle"):
        mfnb.build(base, tmp_path / "out2", "s", "d", mark=tmp_path / "bundle" / mfnb.MARK)
