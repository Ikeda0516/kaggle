"""The unattended screening of the public notebooks (allnb.py)."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from casmi import allnb  # noqa: E402  (src layout)


def lists(*rows):
    return {f"m{i}": list(r) for i, r in enumerate(rows)}


def test_rr_and_hits():
    g = {"m0": ["A", "B"], "m1": ["C"], "m2": []}
    a = {"m0": "B", "m1": "X", "m2": "Y", "m3": "Z"}
    assert allnb.rr(g, a).to_dict() == {"m0": 0.5, "m1": 0, "m2": 0, "m3": 0}


def test_the_26th_guess_never_counts():
    g = {"m0": [f"K{i}" for i in range(25)] + ["A"]}
    assert allnb.rr(g, {"m0": "A"})["m0"] == 0


def test_fuse_keeps_the_base_order_without_weight_and_adds_new_keys():
    b, o = lists("AB", "C"), lists("BX", "DE")
    assert allnb.fuse(b, o, 5, 0.0) == {"m0": ["A", "B"], "m1": ["C"]}
    f = allnb.fuse(b, o, 5, 0.8)
    assert set(f["m0"]) == {"A", "B", "X"}
    assert f["m0"][0] == "B"
    assert f["m1"][0] == "C"
    assert (
        len(allnb.fuse(lists(range(30)), lists(range(30, 60)), 5, 1)["m0"])
        == 25
    )


def test_fuse_ignores_repeats_and_unreadable_guesses():
    f = allnb.fuse(lists(["A", None, "A", "B"]), lists(["", "B"]), 5, 0.0)
    assert f["m0"] == ["A", "B"]


def test_unreadable_guesses_keep_their_rank_in_the_metric():
    g = {"m0": [None, "A", "A"]}
    assert allnb.rr(g, {"m0": "A"})["m0"] == 0.5


def test_a_junk_list_never_earns_the_gain_of_removing_repeats():
    ans = {f"m{i}": f"T{i}" for i in range(60)}
    base = {m: ["W", "W", None, t] for m, t in ans.items()}
    other = {m: ["J"] for m in ans}
    g = allnb.gain(base, other, ans)
    assert g["diff"] == 0 and g["better"] == 0
    assert allnb.greedy(base, {"junk": other}, ans) == []
    assert allnb.nested(base, {"junk": other}, ans) == (0.0, 0.0)


def test_nested_finds_a_real_gain_only():
    ans = {f"m{i}": f"T{i}" for i in range(90)}
    base = {
        m: (["W"] if i % 3 == 0 else [t])
        for i, (m, t) in enumerate(ans.items())
    }
    good = {m: [t] for m, t in ans.items()}
    d, se = allnb.nested(base, {"good": good}, ans)
    assert d > 3 * se > 0


def test_the_gain_of_a_useless_list_is_not_positive():
    rng = np.random.default_rng(0)
    ans = {f"m{i}": f"T{i}" for i in range(120)}
    base = {
        m: [f"W{m}"] * int(rng.integers(0, 2)) + [t] for m, t in ans.items()
    }
    other = {m: [f"N{m}{k}" for k in range(25)] for m in ans}
    g = allnb.gain(base, other, ans)
    assert g["diff"] <= 0.002
    assert g["rescued"] == 0


def test_the_gain_of_a_useful_list_is_found_out_of_fold():
    ans = {f"m{i}": f"T{i}" for i in range(120)}
    base = {
        m: (["W"] if i % 3 == 0 else [t])
        for i, (m, t) in enumerate(ans.items())
    }
    other = {m: [t] for m, t in ans.items()}
    g = allnb.gain(base, other, ans)
    assert g["rescued"] == 40
    assert g["diff"] > 5 * g["se"] > 0
    assert g["n"] == 120


def test_gain_of_nothing_is_zero():
    g = allnb.gain({}, {}, {})
    assert g["n"] == 0 and g["diff"] == 0 and g["se"] == 0


def test_passing_needs_a_gain_or_rescues_and_no_leak():
    ok = dict(diff=0.02, se=0.01, rescued=0)
    assert allnb.passed(dict(status="ok", leak="no", gain=ok))
    assert not allnb.passed(dict(status="ok", leak="yes", gain=ok))
    assert not allnb.passed(dict(status="error", leak="no", gain=ok))
    low = dict(diff=0.005, se=0.01, rescued=1)
    assert not allnb.passed(dict(status="ok", leak="no", gain=low))
    assert allnb.passed(
        dict(status="ok", leak="no", gain=dict(low, rescued=2))
    )
    assert not allnb.passed(dict(status="ok", leak="no"))
    neg = dict(diff=-0.02, se=0.01, rescued=1)
    assert not allnb.passed(dict(status="ok", leak="no", gain=neg))


def mount(tmp_path, meta, subst=None, libs=(), known=()):
    meta = dict(data=[], kernels=[], models=[]) | meta
    return allnb.mounts(meta, tmp_path, subst or {}, set(libs), set(known))


def test_mounts_substitute_the_filtered_libraries(tmp_path):
    for d in ("a__x", "samartalwar__lib_np2b"):
        (tmp_path / d).mkdir()
    m = mount(
        tmp_path,
        dict(data=["a/x", "samartalwar/lib"]),
        {"samartalwar__lib": "samartalwar__lib_np2b"},
        libs={"samartalwar__lib"},
        known={"a__x", "samartalwar__lib"},
    )
    assert m["missing"] == [] and m["leak"] == "no"
    assert m["mounts"] == [
        "a__x:/kaggle/input/datasets/a/x",
        "samartalwar__lib_np2b:/kaggle/input/datasets/samartalwar/lib",
    ]


def test_mounts_report_what_is_missing_and_what_leaks(tmp_path):
    (tmp_path / "b__lib2").mkdir()
    meta = dict(data=["a/x", "b/lib2"], kernels=["u/k"], models=["m/o/d"])
    m = mount(tmp_path, meta, libs={"b__lib2"})
    assert set(m["missing"]) == {"a__x", "kernel__u__k", "model m/o/d"}
    assert m["leak"] == "yes"


def test_an_unknown_input_is_unverified(tmp_path):
    for d in ("a__x", "kernel__u__k"):
        (tmp_path / d).mkdir()
    assert mount(tmp_path, dict(data=["a/x"]))["leak"] == "unverified"
    ok = mount(tmp_path, dict(data=["a/x"]), known={"a__x"})
    assert ok["leak"] == "no"
    assert mount(tmp_path, dict(kernels=["u/k"]))["leak"] == "unverified"


@pytest.mark.parametrize(
    "bad",
    ["../x/y", "a/b/c", "a/-b", "a/b c", "a", "", "a/..", "é/x", "a/b:c"],
)
def test_odd_names_are_missing_not_mounted(tmp_path, bad):
    m = mount(tmp_path, dict(data=[bad], kernels=[bad]))
    assert len(m["missing"]) == 2 and not m["mounts"]


def test_a_link_is_not_an_input(tmp_path):
    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "a__x")
    assert mount(tmp_path, dict(data=["a/x"]))["missing"] == ["a__x"]


def plan(root, ids):
    for i in ids:
        (root / "nb" / i).mkdir(parents=True)
        (root / "nb" / i / "meta.json").write_text(
            json.dumps(dict(ref=f"u/{i}", data=[], kernels=[], models=[]))
        )
    (root / "plan.tsv").write_text("".join(f"{i}\tu/{i}\n" for i in ids))


def put(root, job, **kw):
    r = dict(status="ok", leak="no") | kw
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / f"{job}.json").write_text(json.dumps(r))


GOOD = dict(diff=0.05, se=0.01, rescued=3)
BAD = dict(diff=-0.05, se=0.01, rescued=0)


def test_what_works_is_decided_by_the_notebook_alone():
    r = dict(status="ok", leak="no", mrr=0.1, gain=BAD)
    assert allnb.works(r)
    for k, v in dict(status="partial", leak="yes", mrr=0.01).items():
        assert not allnb.works(r | {k: v})
    assert not allnb.works({}) and not allnb.works(r | dict(gain=None))


def test_every_notebook_is_claimed_once_in_the_order_of_the_plan(tmp_path):
    plan(tmp_path, ["n1", "n2", "n3"])
    s = allnb.Stream(tmp_path)
    got = [s.next() for _ in range(4)]
    assert got[:3] == [("n1", "np2b2f"), ("n2", "np2b2f"), ("n3", "np2b2f")]
    assert got[3] is None


def test_the_wide_lanes_finish_stage_one_first(tmp_path):
    plan(tmp_path, ["n1", "n2", "n3"])
    s = allnb.Stream(tmp_path)
    s.next(), s.next()
    put(tmp_path, "n1@np2b2f", gain=BAD, mrr=0.3)
    put(tmp_path, "n2@np2b2f", gain=GOOD, mrr=0.0)
    assert s.next() == ("n3", "np2b2f")
    assert s.next() == ("n1", "np3")
    assert s.next() is None
    put(tmp_path, "n1@np3", gain=GOOD, mrr=0.3)
    assert [s.next() for _ in range(3)] == [
        ("n1", "nk2f"),
        ("n1", "nkf"),
        None,
    ]


def test_the_deep_lane_takes_the_later_stages_first(tmp_path):
    plan(tmp_path, ["n1", "n2", "n3", "n4"])
    s = allnb.Stream(tmp_path, deep=True)
    s.next(), s.next(), s.next()
    put(tmp_path, "n1@np2b2f", gain=BAD, mrr=0.3)
    put(tmp_path, "n2@np2b2f", gain=GOOD, mrr=0.3)
    put(tmp_path, "n3@np2b2f", gain=GOOD, mrr=0.3)
    put(tmp_path, "n3@np3", gain=GOOD, mrr=0.3)
    got = [s.next() for _ in range(5)]
    assert got[:2] == [("n3", "nk2f"), ("n3", "nkf")]
    assert got[2:4] == [("n2", "np3"), ("n1", "np3")]
    assert got[4] == ("n4", "np2b2f")


def test_a_dead_claim_is_taken_over_once(tmp_path):
    plan(tmp_path, ["n1"])
    s = allnb.Stream(tmp_path)
    assert s.next() == ("n1", "np2b2f")
    assert s.next() is None
    beat = tmp_path / "claims" / "n1@np2b2f" / "beat"
    old = time.time() - allnb.STALE - 10
    os.utime(beat, (old, old))
    assert s.next() == ("n1", "np2b2f")
    os.utime(beat, (old, old))
    assert s.next() is None  # two tries: recorded as lost
    r = json.loads((tmp_path / "results" / "n1@np2b2f.json").read_text())
    assert r["status"] == "lost"


def test_a_torn_result_never_stops_the_stream(tmp_path):
    plan(tmp_path, ["n1", "n2"])
    s = allnb.Stream(tmp_path)
    s.next()
    (tmp_path / "results").mkdir(exist_ok=True)
    (tmp_path / "results" / "n1@np2b2f.json").write_text("{")
    assert s.next() == ("n2", "np2b2f")
    assert s.next() is None


def test_the_last_stage_takes_the_best_and_has_a_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(allnb, "MAX_STAGE3", 2)
    ids = [f"n{i}" for i in range(6)]
    plan(tmp_path, ids)
    s = allnb.Stream(tmp_path, deep=True)
    for _ in ids:
        s.next()
    for i in ids:
        g = dict(diff=0.01 * (1 + int(i[1])), se=0.001, rescued=0)
        put(tmp_path, f"{i}@np2b2f", gain=g, mrr=0.3)
        put(tmp_path, f"{i}@np3", gain=g, mrr=0.3)
    got = []
    while (j := s.next()) is not None:
        got.append(j)
    assert {x[0] for x in got} == {"n5", "n4"}
    assert len(got) == 2 * len(allnb.STAGE3)


def test_bad_ids_in_the_plan_are_skipped(tmp_path):
    plan(tmp_path, ["n1"])
    with open(tmp_path / "plan.tsv", "a") as f:
        f.write("../x\tu/x\nn9\tu/n9\n\n")
    s = allnb.Stream(tmp_path)
    assert s.next() == ("n1", "np2b2f")
    assert s.next() is None


CSV = "molecule_id,smiles\nm0,CCO;CCN\nm1,CCC\n"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A root with one notebook, a fake box and a tiny set."""
    root, base = tmp_path / "allnb", tmp_path / "b"
    plan(root, ["n1"])
    (root / "nb/n1/nb.ipynb").write_text("{}")
    (base / "in/np2b2f_comp").mkdir(parents=True)
    (base / "run").mkdir()
    ch = tmp_path / "chain"
    (ch / "ma").mkdir(parents=True)
    (ch / "ma/sub_ma5_base_np2b2f.csv").write_text(
        "molecule_id,smiles\nm0,CCN;CCO\nm1,CCCC\n"
    )
    pd.DataFrame(
        dict(molecule_id=["m0", "m1"], set="N2", smiles=["CCO", "CCC"])
    ).to_parquet(ch / "ans_np2b2.parquet")
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    monkeypatch.setattr(allnb, "in_tune", lambda k: True)
    r = allnb.Runner(root, base, ch, tmp_path / "oof", gpu="0")
    monkeypatch.setattr(r, "canary", lambda b=None: True)
    monkeypatch.setattr(r, "free_gb", lambda: 1e6)
    return r, tmp_path


def box(text, rc=0, sub=CSV, name="submission.csv"):
    def run(self, run_name, mount, hours, log, beat, env="env_all"):
        beat()
        log.write_text(text)
        if sub is not None:
            (self.base / "run" / run_name / "work" / name).write_text(sub)
        return rc

    return run


def result(r, job="n1@np2b2f"):
    return json.loads((r.root / f"results/{job}.json").read_text())


def go(r, job=("n1", "np2b2f")):
    assert r.stream.claim(*job)
    return r.one(*job)


def test_a_run_is_scored_and_its_directory_removed(lab, monkeypatch):
    r, tmp = lab
    monkeypatch.setattr(allnb.Runner, "box", box("fine"))
    assert go(r)
    out = result(r)
    assert out["status"] == "ok"
    assert out["mrr"] == 1.0 and out["base"] == 0.25
    assert out["gain"]["rescued"] == 1
    assert not (r.base / "run/allnb_n1_np2b2f").exists()
    assert (r.root / "subs/n1@np2b2f.csv").exists()
    r.report()
    text = (tmp / "oof/allnb_report.md").read_text()
    assert "u/n1" in text


def test_the_half_for_the_final_check_is_never_reported(lab, monkeypatch):
    r, _ = lab
    key = allnb.key_of("CCO")
    monkeypatch.setattr(allnb, "in_tune", lambda k: k == key)
    monkeypatch.setattr(allnb.Runner, "box", box("fine"))
    go(r)
    assert result(r)["gain"]["n"] == 1 and result(r)["n"] == 1


@pytest.mark.parametrize(
    "text,rc,sub,want",
    [
        ("boom ValueError: x", 1, None, "no submission"),
        ("", 124, None, "time"),
        ("", 125, None, "quota"),
        ("fine", 0, "molecule_id,smiles\n", "empty"),
        ("fine", 0, "molecule_id,smiles\nm0, ; ;\n", "empty"),
        ("fine", 0, "id,x\n1,2\n", "empty"),
        ("fine", 0, ",".join(f"c{i}" for i in range(50)) + "\n1", "empty"),
        ("fine", 1, CSV, "partial"),
    ],
)
def test_failures_are_recorded(lab, monkeypatch, text, rc, sub, want):
    r, _ = lab
    monkeypatch.setattr(allnb.Runner, "box", box(text, rc, sub))
    go(r)
    assert result(r)["status"] == want
    assert not allnb.passed(result(r))
    assert not (r.base / "run/allnb_n1_np2b2f").exists()


def test_a_submission_that_is_a_link_is_refused(lab, monkeypatch):
    r, _ = lab

    def run(self, name, mount, hours, log, beat, env="env_all"):
        log.write_text("")
        os.symlink(
            "/etc/hostname", self.base / "run" / name / "work/submission.csv"
        )
        return 0

    monkeypatch.setattr(allnb.Runner, "box", run)
    go(r)
    assert result(r)["status"] == "no submission"
    assert not (r.root / "subs/n1@np2b2f.csv").exists()


def test_a_submission_that_is_too_large_is_refused(lab, monkeypatch):
    r, _ = lab
    big = CSV + "x," + "C" * (6 << 20)
    monkeypatch.setattr(allnb.Runner, "box", box("", 0, big))
    go(r)
    assert result(r)["status"] == "no submission"


def test_long_and_odd_smiles_never_reach_rdkit(lab, monkeypatch):
    r, tmp = lab
    f = tmp / "s.csv"
    f.write_text(
        "molecule_id,smiles\nm0," + "C" * 5000 + ";CCO\nzz,CCC\nm1\nm1,x;C C\n"
    )
    got = r.lists(f, {"m0", "m1"})
    assert got["m0"][0] is None and got["m0"][1] == allnb.key_of("CCO")
    assert got["m1"][0] is None
    assert "zz" not in got


def test_a_scorer_that_hangs_or_dies_is_a_result(lab, monkeypatch):
    r, _ = lab
    monkeypatch.setattr(allnb.Runner, "box", box("fine"))
    n = []
    monkeypatch.setattr(r, "lists", lambda p, ids, beat=None: n.append(1))
    monkeypatch.setattr(r, "base_lists", lambda s, ids: {"m0": ["A"]})
    go(r)
    assert result(r)["status"] == "unreadable" and len(n) == 2


def test_the_helper_has_a_time_limit_and_beats(lab):
    r, _ = lab
    beats = []
    t = time.time()
    rc = r.child(["sleep", "60"], 1.5, lambda: beats.append(1))
    assert rc != 0 and time.time() - t < 10 and beats


def test_a_crash_of_the_runner_is_a_result(lab, monkeypatch):
    r, _ = lab

    def run(self, *a):
        raise OSError("disk")

    monkeypatch.setattr(allnb.Runner, "box", run)
    assert go(r)
    assert result(r)["status"] == "error" and "disk" in result(r)["why"]


def test_a_box_that_does_not_work_burns_nothing(lab, monkeypatch):
    r, _ = lab
    monkeypatch.setattr(r, "canary", lambda b=None: False)
    monkeypatch.setattr(allnb.time, "sleep", lambda s: None)
    monkeypatch.setattr(allnb.Runner, "box", box("bwrap: no", 2, None))
    r.loop(1)
    assert (
        not list((r.root / "results").glob("*"))
        or not (r.root / "results").exists()
    )
    monkeypatch.setattr(r, "canary", lambda b=None: True)
    r.loop(1)
    assert result(r)["status"] == "no submission"


def test_low_disk_gives_the_job_back(lab, monkeypatch):
    r, _ = lab

    def run(self, *a):
        raise allnb.LowDiskError("x")

    monkeypatch.setattr(allnb.Runner, "box", run)
    assert go(r) is False
    assert not (r.root / "results/n1@np2b2f.json").exists()
    assert r.stream.next() == ("n1", "np2b2f")


def test_the_third_time_on_a_full_disk_is_a_result(lab, monkeypatch):
    r, _ = lab

    def run(self, *a):
        raise allnb.LowDiskError("x")

    monkeypatch.setattr(allnb.Runner, "box", run)
    for _ in range(3):
        go(r)
    assert result(r)["status"] == "low disk"


def test_the_disk_watch_of_the_box_is_not_a_result(lab, monkeypatch):
    r, tmp = lab
    fake_tools(tmp, monkeypatch, "exit 143\n")
    with pytest.raises(allnb.LowDiskError):
        r.box("allnb_x_y", [], 5, tmp / "l", lambda: 0)


def test_the_keys_are_made_once(lab, monkeypatch):
    r, _ = lab
    monkeypatch.setattr(allnb.Runner, "box", box("fine"))
    go(r)
    monkeypatch.setattr(
        r, "lists", lambda *a: (_ for _ in ()).throw(AssertionError)
    )
    assert r.own_lists("n1", "np2b2f", {"m0"})["m0"]
    (r.chain / "ma/sub_ma5_base_np2b2f.csv").unlink()
    assert set(r.base_lists("np2b2f", {"m0"})) == {"m0"}


def test_keys_are_kept_and_shared(tmp_path, monkeypatch):
    k = allnb.Keys(tmp_path / "x/c.sqlite", procs=2)
    got = k.get(["CCO", "CCC", "CCO", "not a smiles"])
    assert got["CCO"] == allnb.key_of("CCO") and got["not a smiles"] is None
    again = allnb.Keys(tmp_path / "x/c.sqlite")
    monkeypatch.setattr(allnb, "mp", None)  # nothing is computed twice
    assert again.get(["CCC", "not a smiles", "CCO"]) == got


def test_many_keys_are_made_in_parallel(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    xs = ["C" * n + "O" for n in range(1, 60)]
    got = allnb.Keys(tmp_path / "c.sqlite", procs=3).get(xs)
    assert got == {x: allnb.key_of(x) for x in xs}


def test_an_early_error_gets_a_second_chance_with_older_packages(
    lab, monkeypatch
):
    r, _ = lab
    (r.base / "env_old").mkdir()
    seen = []

    def run(self, name, mount, hours, log, beat, env="env_all"):
        seen.append(env)
        log.write_text("TypeError")
        if env == "env_old":
            (self.base / "run" / name / "work/submission.csv").write_text(CSV)
            return 0
        (self.base / "run" / name / "work/left").write_text("x")
        return 1

    monkeypatch.setattr(allnb.Runner, "box", run)
    go(r)
    assert seen == ["env_all", "env_old"]
    assert result(r)["status"] == "ok" and result(r)["env"] == "env_old"


@pytest.mark.parametrize("rc", [0, 124, 125])
def test_other_ends_get_no_second_chance(lab, monkeypatch, rc):
    r, _ = lab
    (r.base / "env_old").mkdir()
    seen = []

    def run(self, name, mount, hours, log, beat, env="env_all"):
        seen.append(env)
        log.write_text("")
        return rc

    monkeypatch.setattr(allnb.Runner, "box", run)
    go(r)
    assert seen == ["env_all"]


def test_package_managers_are_not_inputs(tmp_path):
    m = mount(tmp_path, dict(kernels=["packagemanager/pm-1"]))
    assert m["missing"] == [] and m["leak"] == "no"


def test_choosing_among_many_useless_lists_gives_no_honest_gain():
    rng = np.random.default_rng(1)
    ans = {f"m{i}": f"T{i}" for i in range(70)}
    base = {
        m: (["W", t] if rng.random() < 0.4 else [t]) for m, t in ans.items()
    }
    many = {
        f"l{j}": {
            m: [t if rng.random() < 0.3 else "W"] for m, t in ans.items()
        }
        for j in range(40)
    }
    d, se = allnb.nested(base, many, ans)
    assert d < 0.15  # far below the optimistic steps
    junk = {
        f"j{j}": {m: [f"X{rng.integers(9)}"] for m in ans} for j in range(40)
    }
    d, se = allnb.nested(base, junk, ans)
    assert d <= 0.001


def test_missing_inputs_do_not_start_the_box(lab, monkeypatch):
    r, _ = lab
    (r.root / "nb/n1/meta.json").write_text(
        json.dumps(dict(ref="u/n1", data=["a/b"], kernels=[], models=[]))
    )

    def run(self, *a):
        raise AssertionError("started")

    monkeypatch.setattr(allnb.Runner, "box", run)
    go(r)
    out = result(r)
    assert out["status"] == "missing" and out["missing"] == ["a__b"]


def test_what_the_box_is_given(lab, monkeypatch):
    r, _ = lab
    for d in ("a__b", allnb.MB + "_np2b"):
        (r.base / "in" / d).mkdir()
    (r.root / "nb/n1/meta.json").write_text(
        json.dumps(dict(ref="u/n1", data=["a/b", allnb.MB.replace("__", "/")]))
    )
    seen = []

    def run(self, name, mount, hours, log, beat, env="env_all"):
        seen.extend([name, mount, hours])
        log.write_text("")
        return 1

    monkeypatch.setattr(allnb.Runner, "box", run)
    go(r)
    assert seen[0] == "allnb_n1_np2b2f" and seen[2] == allnb.HOURS["np2b2f"]
    assert seen[1][0].startswith("np2b2f_comp:/kaggle/input/competitions/")
    assert seen[1][1] == "a__b:/kaggle/input/datasets/a/b"
    assert seen[1][2].startswith(allnb.MB + "_np2b:")


def fake_tools(tmp_path, monkeypatch, body):
    t = tmp_path / "cwd"
    (t / "tools").mkdir(parents=True)
    (t / "tools/dbox.sh").write_text(body)
    monkeypatch.chdir(t)
    monkeypatch.setattr(allnb, "POLL", 0.2)


def test_the_box_command_and_its_end(lab, monkeypatch):
    r, tmp = lab
    fake_tools(tmp, monkeypatch, 'echo "$@"; echo "$DBOX_ENV"; exit 7\n')
    log = tmp / "l"
    assert r.box("allnb_x_y", ["c:/kaggle/input/c"], 5, log, lambda: 0) == 7
    text = log.read_text()
    assert (
        "run allnb_x_y --gpu 0 --hours 5 --mount c:/kaggle/input/c --" in text
    )
    assert "env_all" in text


def test_the_box_is_killed_at_the_time_limit_and_on_a_full_disk(
    lab, monkeypatch
):
    r, tmp = lab
    fake_tools(tmp, monkeypatch, "exec sleep 60\n")
    (r.base / "run/allnb_x_y").mkdir()
    t = time.time()
    assert r.box("allnb_x_y", [], -0.25, tmp / "l", lambda: 0) == 124
    monkeypatch.setattr(r, "size_gb", lambda d: 99)
    assert r.box("allnb_x_y", [], 5, tmp / "l", lambda: 0) == 125
    monkeypatch.setattr(r, "free_gb", lambda: 1)
    with pytest.raises(allnb.LowDiskError):
        r.box("allnb_x_y", [], 5, tmp / "l", lambda: 0)
    assert time.time() - t < 40


def test_the_size_of_a_directory(lab):
    r, tmp = lab
    (tmp / "d").mkdir()
    (tmp / "d/f").write_bytes(b"x" * (1 << 20))
    assert 0.0005 < r.size_gb(tmp / "d") < 0.01
    assert r.size_gb(tmp / "none") == 0


def test_wipe_touches_only_our_run_directories(lab):
    r, tmp = lab
    for d in ("run/ma_x", "run/allnb_a_b/work/ro", "in/allnb_z"):
        (r.base / d).mkdir(parents=True)
    (tmp / "keep").mkdir()
    os.symlink(tmp / "keep", r.base / "run/allnb_link")
    os.symlink(tmp / "keep", r.base / "run/allnb_a_b/work/out")
    (tmp / "keep/f").write_text("x")
    os.chmod(r.base / "run/allnb_a_b/work/ro", 0)
    for d in ("run/ma_x", "in/allnb_z", "run/allnb_link", "run/allnb_a_b"):
        r.wipe(r.base / d)
    assert (r.base / "run/ma_x").exists() and (r.base / "in/allnb_z").exists()
    assert (tmp / "keep/f").exists()
    assert not (r.base / "run/allnb_a_b").exists()


def test_a_job_taken_by_another_worker_is_left_alone(lab, monkeypatch):
    r, _ = lab

    def run(self, name, mount, hours, log, beat, env="env_all"):
        (self.root / "claims/n1@np2b2f/owner").write_text("another")
        log.write_text("")
        return 0

    monkeypatch.setattr(allnb.Runner, "box", run)
    go(r)
    assert not (r.root / "results/n1@np2b2f.json").exists()
    assert (r.base / "run/allnb_n1_np2b2f").exists()


def test_tidy_removes_what_dead_workers_left(lab):
    r, _ = lab
    for n in ("n1_np2b2f", "n2_np2b2f"):
        (r.base / f"run/allnb_{n}").mkdir()
    r.stream.claim("n1", "np2b2f")
    old = time.time() - 3 * allnb.STALE
    os.utime(r.base / "run/allnb_n2_np2b2f", (old, old))
    r.tidy()
    assert (r.base / "run/allnb_n1_np2b2f").exists()
    assert not (r.base / "run/allnb_n2_np2b2f").exists()


def test_the_loop_stops_at_the_stop_file_and_waits_on_low_disk(
    lab, monkeypatch
):
    r, _ = lab
    monkeypatch.setattr(allnb.Runner, "box", box("fine"))
    (r.root / "STOP").touch()
    assert r.loop(1) == 0
    (r.root / "STOP").unlink()
    slept = []
    monkeypatch.setattr(allnb.time, "sleep", slept.append)
    monkeypatch.setattr(r, "free_gb", lambda: 100 if len(slept) < 3 else 1e6)
    assert r.loop(1) >= 1
    assert slept[:3] == [300, 300, 300]


def test_the_loop_waits_while_others_work(lab, monkeypatch):
    r, _ = lab
    monkeypatch.setattr(allnb.Runner, "box", box("", 1, None))
    (r.root / "claims/n9@np2b2f").mkdir()
    (r.root / "claims/n9@np2b2f/beat").touch()
    slept = []

    def sleep(x):
        slept.append(x)
        if slept.count(120) >= 3:
            f = r.root / "claims/n9@np2b2f/beat"
            f.unlink(missing_ok=True)

    monkeypatch.setattr(allnb.time, "sleep", sleep)
    assert r.loop(1) == 1
    assert slept.count(120) >= 3


def test_no_job_starts_that_cannot_end_in_time(lab, monkeypatch):
    r, _ = lab
    monkeypatch.setattr(allnb.Runner, "box", box("fine"))
    r.born = time.time() - allnb.LIFE + 3 * 3600
    assert r.loop(1) == 0
    assert r.stream.next() == ("n1", "np2b2f")


def test_greedy_picks_the_list_that_helps_and_stops():
    ans = {f"m{i}": f"T{i}" for i in range(90)}
    base = {
        m: (["W"] if i % 3 == 0 else [t])
        for i, (m, t) in enumerate(ans.items())
    }
    good = {m: [t] for m, t in ans.items()}
    junk = {m: ["J1", "J2"] for m in ans}
    got = allnb.greedy(base, {"good": good, "junk": junk}, ans)
    assert [s["add"] for s in got] == ["good"]
    assert got[0]["mrr"] > 0.8
