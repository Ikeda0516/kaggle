"""H-STACK1: stackings with what one run of the 0.505 chain gives.

PLAN.md H-STACK1 (12-03): the features and the candidates are limited to
the 0.505 chain's list, our own list (late candidates dropped) and the
chain's scored candidates, so a notebook that runs one chain can repeat
the order. Written before src/casmi/lab/single.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

from casmi.lab import cvset, ens, single, stack  # noqa: E402
from casmi.lab.names import LISTS, NUM, RANKS  # noqa: E402
from test_ranklab import make_set  # noqa: E402

ONE = ("ma5_base", "own_p5")
REAL = stack.options


@pytest.fixture
def sets(tmp_path):
    for i, name in enumerate(("b1n", "np3", "b1n9")):
        make_set(tmp_path / "cv", name, seed=i)
    s = cvset.load(tmp_path, ("b1n", "np3", "b1n9"))
    # Column 7: listed by the 0.509 chain only (not by the 0.505 chain,
    # not by our list, not scored). Make it the answer of every molecule.
    for n in ("ma5_base", "own_p5"):
        s.rank[n][:, 7] = float("nan")
    s.scored[:, 7] = False
    s.rank["ma509_base"][:, 7] = 1.0
    return s


def quick(**more):
    o = dict(
        REAL(0),
        n_models=0,
        base="own_p5",
        epochs=6,
        loss="ce",
        lr=1e-2,
        wd=0.0,
        bound=0.0,
        noise=0.0,
        width=8,
        layers=1,
        drop=0.0,
    )
    o.update(more)
    return o


def test_the_features_hold_only_the_given_lists(sets):
    full = stack.features(sets, {}).shape[-1]
    one = stack.features(sets, {}, ONE).shape[-1]
    assert full == 2 * len(LISTS) + 1 + 2 * len(NUM) + len(RANKS)
    assert one == full - 2 * (len(LISTS) - len(ONE))


def test_the_universe_is_what_one_chain_gives(sets):
    u = stack.universe(sets, ONE)
    assert not u[:, 7].any()
    assert u[:, :7].equal(sets.valid[:, :7])
    assert stack.universe(sets, LISTS).equal(sets.valid)


def test_a_candidate_of_the_other_chain_is_never_ranked(sets, monkeypatch):
    sets.hit[:] = False
    sets.hit[:, 7] = True
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    r = stack.job(sets, {}, 0, log=lambda *a: None, lists=ONE)
    assert r["kind"] == "stack1" and r["lists"] == list(ONE)
    # The answer is out of reach of one chain: every RR is 0, and the
    # 0.509 list (which holds it first) keeps its own reference.
    assert r["p5"]["tune"] == 0 and r["p5"]["hold"] == 0
    assert r["kmax1"]["tune"] < 0


def test_the_references_are_those_of_the_full_sets(sets, monkeypatch):
    monkeypatch.setattr(stack, "options", lambda seed: quick(lr=0.0))
    r = stack.job(sets, {}, 0, log=lambda *a: None, lists=ONE)
    refs = ens.references(sets)
    want = cvset.summary(sets, refs["p5"], refs["kmax1"])
    got = r["kmax1"]
    # p5 against kmax1 on the full sets equals the unchanged stack (lr 0,
    # base own_p5) against kmax1.
    assert got["hold"] == pytest.approx(want["hold"], abs=1e-6)


def test_a_base_of_the_other_chain_becomes_our_list(sets, monkeypatch):
    monkeypatch.setattr(
        stack, "options", lambda seed: quick(base="own_k1p5", lr=0.0)
    )
    r = stack.job(sets, {}, 0, log=lambda *a: None, lists=ONE)
    assert r["options"]["base"] == "own_p5"
    assert abs(r["p5"]["tune"]) < 1e-6 and abs(r["p5"]["hold"]) < 1e-6


def test_the_full_stack_is_unchanged(sets, monkeypatch):
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    r = stack.job(sets, {}, 0, log=lambda *a: None)
    assert r["kind"] == "stack" and "lists" not in r


def test_kept_nets_repeat_the_order(sets, monkeypatch, tmp_path):
    monkeypatch.setattr(stack, "options", lambda seed: quick(epochs=9))
    keep = tmp_path / "keep"
    r = stack.job(sets, {}, 0, log=lambda *a: None, lists=ONE, keep=keep)
    saved = stack.load(keep)
    assert saved["lists"] == list(ONE) and saved["models"] == []
    s = stack.rescore(saved, sets, {})
    view = stack.restricted(sets, ONE)
    rr = view.rr(s)
    ref = ens.references(sets)["p5"]
    again = cvset.summary(sets, rr, ref)
    assert again["clean_tune"] == pytest.approx(
        r["p5"]["tune_fit"], abs=1e-5
    )
    assert again["hold"] == pytest.approx(r["p5"]["hold"], abs=1e-5)


def test_the_worker_runs_a_stack1_job(sets, monkeypatch):
    from casmi.lab import worker

    monkeypatch.setattr(stack, "options", lambda seed: quick())

    class Fake:
        pass

    lab = Fake()
    lab.sets = sets
    lab.models = lambda: {}
    lab.halt = lambda rid: (lambda: None)
    r = worker.Lab.do(lab, "q00000", dict(kind="stack1", seed=0, lists=ONE))
    assert r["kind"] == "stack1"


def test_the_runner_claims_writes_and_skips(tmp_path, monkeypatch):
    for i, name in enumerate(("b1n", "np3")):
        make_set(tmp_path / "pack/cv", name, n=30, seed=i)
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    root = tmp_path / "lab"
    argv = [str(tmp_path / "pack"), str(root), "--cpu", "--first", "0"]
    argv += ["--pause", "0"]
    assert single.main(argv + ["--count", "2"]) == 0
    runs = sorted(p.name for p in (root / "runs").iterdir())
    assert runs == ["q00000", "q00001"]
    r = json.loads((root / "runs/q00000/result.json").read_text())
    assert r["kind"] == "stack1" and r["id"] == "q00000"
    assert r["seconds"] >= 0
    # The evaluated networks are kept with the record.
    saved = stack.load(root / "runs/q00000")
    assert saved["sets"] == ["b1n", "np3"] and len(saved["nets"]) == 4
    assert saved["models"] == r["models"]
    before = (root / "runs/q00000/result.json").stat().st_mtime_ns
    assert single.main(argv + ["--count", "3"]) == 0
    after = (root / "runs/q00000/result.json").stat().st_mtime_ns
    assert before == after
    assert (root / "runs/q00002/result.json").exists()


def test_a_failed_job_is_recorded_and_the_rest_go_on(tmp_path, monkeypatch):
    for i, name in enumerate(("b1n", "np3")):
        make_set(tmp_path / "pack/cv", name, n=30, seed=i)
    real = stack.job

    def flaky(sets, models, seed, *a, **k):
        if seed == 0:
            raise FloatingPointError("boom")
        return real(sets, models, seed, *a, **k)

    monkeypatch.setattr(stack, "job", flaky)
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    root = tmp_path / "lab"
    argv = [str(tmp_path / "pack"), str(root), "--cpu", "--pause", "0"]
    assert single.main(argv + ["--first", "0", "--count", "2"]) == 0
    assert (root / "runs/q00000/failed.json").exists()
    assert (root / "runs/q00001/result.json").exists()


def pack_and_argv(tmp_path):
    for i, name in enumerate(("b1n", "np3")):
        make_set(tmp_path / "pack/cv", name, n=30, seed=i)
    root = tmp_path / "lab"
    return root, [str(tmp_path / "pack"), str(root), "--cpu", "--pause", "0"]


def test_a_gpu_error_gives_the_seed_back(tmp_path, monkeypatch):
    root, argv = pack_and_argv(tmp_path)
    real = stack.job

    def oom(sets, models, seed, *a, **k):
        if seed == 0:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(sets, models, seed, *a, **k)

    monkeypatch.setattr(stack, "job", oom)
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    assert single.main(argv + ["--first", "0", "--count", "2"]) == 0
    assert not (root / "runs/q00000").exists()
    assert (root / "runs/q00001/result.json").exists()


def test_five_failures_in_a_row_stop_the_runner(tmp_path, monkeypatch):
    root, argv = pack_and_argv(tmp_path)

    def boom(*a, **k):
        raise ValueError("bad")

    monkeypatch.setattr(stack, "job", boom)
    assert single.main(argv + ["--first", "0", "--count", "9"]) == 3
    assert len(list((root / "runs").glob("q*/failed.json"))) == 5


def test_an_interruption_gives_the_seed_back(tmp_path, monkeypatch):
    root, argv = pack_and_argv(tmp_path)

    def stop(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(stack, "job", stop)
    with pytest.raises(KeyboardInterrupt):
        single.main(argv + ["--first", "0", "--count", "2"])
    assert not (root / "runs/q00000").exists()


def test_lists_of_the_other_chain_are_refused(sets, monkeypatch):
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    with pytest.raises(ValueError):
        stack.job(sets, {}, 0, log=lambda *a: None, lists=("ma509_kmax1",))


def test_rescore_never_ranks_out_of_reach(sets, monkeypatch, tmp_path):
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    stack.job(sets, {}, 0, log=lambda *a: None, lists=ONE, keep=tmp_path)
    s = stack.rescore(stack.load(tmp_path), sets, {})
    assert torch.isinf(s[:, 7]).all() and (s[:, 7] < 0).all()
    assert torch.isfinite(s[:, :7]).all()


def test_the_runner_stops_on_the_stop_file(tmp_path, monkeypatch):
    for i, name in enumerate(("b1n", "np3")):
        make_set(tmp_path / "pack/cv", name, n=30, seed=i)
    monkeypatch.setattr(stack, "options", lambda seed: quick())
    root = tmp_path / "lab"
    root.mkdir()
    (root / "STOP_STACK1").touch()
    argv = [str(tmp_path / "pack"), str(root), "--cpu", "--pause", "0"]
    assert single.main(argv + ["--first", "0", "--count", "2"]) == 0
    assert not (root / "runs/q00000").exists()


def test_the_summary_orders_by_the_clean_tune(tmp_path):
    runs = tmp_path / "runs"
    for i, t in enumerate((0.01, 0.03, 0.02)):
        d = runs / f"q{i:05d}"
        d.mkdir(parents=True)
        rec = dict(id=d.name, kind="stack1", tune=t, options={}, seed=i)
        for ref in ("p5", "base", "kmax1", "k1p5"):
            rec[ref] = dict(clean_hold=t, clean_hold_se=0.001, later=0.0,
                            later_n=0, later_se=0.0)
        rec["first_changed"] = {"ma5_base": 0.1, "ma509_kmax1": 0.1}
        (d / "result.json").write_text(json.dumps(rec))
    (runs / "s00001").mkdir()
    (runs / "s00001/result.json").write_text(
        json.dumps(dict(kind="stack", tune=9.0))
    )
    rows = single.summary(tmp_path)
    assert [r["id"] for r in rows] == ["q00001", "q00002", "q00000"]
