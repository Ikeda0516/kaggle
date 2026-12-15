"""12-11 H-PCNET: exp/2026-12-11/pcnet.py applies the Kaggle point-cloud cell to one chain's box lists as a new box tag."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp" / "2026-12-11"))
import pcnet as N  # noqa: E402

SETS = ("np2b2f", "ev250")


def tree(tmp_path, sets=SETS):
    own, base = tmp_path / "own", tmp_path / "base"
    for s in sets:
        d = own / f"s531neon@{s}"
        d.mkdir(parents=True)
        pd.DataFrame(dict(molecule_id=["m0", "m1"], smiles=["A;B;C", "D;E"])).to_csv(d / "submission.csv", index=False)
        t = base / "in" / f"{s}_comp"
        t.mkdir(parents=True)
        (t / "test.parquet").write_bytes(b"x")
    return own, base


def fake_run(calls):
    def run(work, inp, ddir, dev):
        calls.append(dict(work=work, inp=inp, ddir=ddir, dev=dev))
        p = Path(work) / "submission.csv"
        sub = pd.read_csv(p, dtype=str)
        sub["smiles"] = [";".join(reversed(s.split(";"))) for s in sub.smiles]
        sub.to_csv(p, index=False)
        return "applied"
    return run


def test_apply_writes_the_new_tag_and_leaves_the_base(tmp_path):
    own, base = tree(tmp_path)
    before = (own / "s531neon@np2b2f" / "submission.csv").read_text()
    calls = []
    res = N.apply("s531neon", "s531neonpc", tmp_path / "ddir", sets=SETS, dev="cpu", own=own, base=base, run=fake_run(calls))
    assert set(res) == set(SETS)
    assert (own / "s531neon@np2b2f" / "submission.csv").read_text() == before
    got = pd.read_csv(own / "s531neonpc@np2b2f" / "submission.csv", dtype=str)
    assert list(got.smiles) == ["C;B;A", "E;D"]
    assert [c["inp"] for c in calls] == [str(base / "in" / f"{s}_comp") for s in SETS]
    assert all(c["ddir"] == str(tmp_path / "ddir") and c["dev"] == "cpu" for c in calls)


def test_plan_refuses_a_missing_source_an_existing_tag_or_a_missing_test(tmp_path):
    own, base = tree(tmp_path)
    with pytest.raises(FileNotFoundError):
        N.plan("nosuch", "x", SETS, own, base)
    (own / "s531neonpc@ev250").mkdir()
    with pytest.raises(FileExistsError):
        N.plan("s531neon", "s531neonpc", SETS, own, base)
    (base / "in" / "np2b2f_comp" / "test.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        N.plan("s531neon", "other", SETS, own, base)


def test_a_failing_cell_leaves_no_half_made_tag(tmp_path):
    own, base = tree(tmp_path)

    def boom(work, inp, ddir, dev):
        raise RuntimeError("no GPU")

    with pytest.raises(RuntimeError):
        N.apply("s531neon", "s531neonpc", tmp_path / "ddir", sets=SETS, dev="cpu", own=own, base=base, run=boom)
    assert not any(p.name.startswith("s531neonpc@") for p in own.iterdir())


def test_a_failure_in_a_later_set_removes_the_earlier_sets_too(tmp_path):
    own, base = tree(tmp_path)
    calls = []
    ok = fake_run(calls)

    def second_fails(work, inp, ddir, dev):
        if "ev250" in inp:
            raise RuntimeError("late")
        return ok(work, inp, ddir, dev)

    with pytest.raises(RuntimeError):
        N.apply("s531neon", "s531neonpc", tmp_path / "ddir", sets=SETS, dev="cpu", own=own, base=base, run=second_fails)
    assert not any(p.name.startswith("s531neonpc@") for p in own.iterdir())


def test_procs_reaches_the_shipped_cell(tmp_path, monkeypatch):
    import types

    own, base = tree(tmp_path)
    seen = []
    mod = types.ModuleType("pc_post")

    def run(work, inp, ddir, dev, procs=None):
        seen.append(procs)
        return "applied"

    mod.run = run
    monkeypatch.setitem(sys.modules, "pc_post", mod)
    N.apply("s531neon", "s531neonpc", tmp_path / "ddir", sets=SETS, dev="cpu", own=own, base=base, procs=12)
    assert seen == [12, 12]
