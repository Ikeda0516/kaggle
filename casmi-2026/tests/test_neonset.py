"""Tests for exp/2026-12-12/neonset.py (H-TUNE follow-up, PLAN.md 12-12): a chain's box lists with neon17 at another point,
replayed from the run's dump."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-12"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp/2026-12-11"))
import neonset as S  # noqa: E402
import neontune as T  # noqa: E402

NEW = (0.85, 0.6, 0.25)


def dump_row(mid, k=8, seed=0, jn=True):
    g = np.random.default_rng(seed)
    return dict(mid=mid, top25=[f"S{mid}_{i}" for i in range(k)], valid=[True] * k, sig_self=list(g.normal(size=k)),
                jn4_z=list(g.normal(size=k)) if jn else None, z_rrf=list(g.normal(size=k)), z_rrf_self=list(g.normal(size=k)))


def run_list(x, point=T.DEFAULT, tail=("T1", "T2")):
    """The list a run leaves: neon17's order of the dumped top25 at point, then the rest of the list."""
    return ";".join([x["top25"][i] for i in T.order(x, *point)] + list(tail))


def test_default_point_gives_the_same_rows():
    xs = {f"m{i}": dump_row(f"m{i}", seed=i, jn=i % 2 == 0) for i in range(6)}
    rows = [(m, run_list(x)) for m, x in xs.items()] + [("u1", "A;B;C")]
    out, st = S.rebuild(rows, xs, T.DEFAULT)
    assert out == rows
    assert st == dict(molecules=7, dumped=6, changed=0)


def test_new_point_reorders_the_first_entries_only():
    xs = {f"m{i}": dump_row(f"m{i}", seed=i) for i in range(30)}
    rows = [(m, run_list(x)) for m, x in xs.items()]
    out, st = S.rebuild(rows, xs, NEW)
    assert st["changed"] > 0
    for (m, old), (m2, new) in zip(rows, out, strict=True):
        assert m == m2
        a, b = old.split(";"), new.split(";")
        k = len(xs[m]["top25"])
        assert b[:k] == [xs[m]["top25"][i] for i in T.order(xs[m], *NEW)]
        assert b[k:] == a[k:] == ["T1", "T2"]
        assert b[0] == a[0]  # neon17 never moves rank 1
        assert sorted(b) == sorted(a)


def test_rows_without_a_dump_stay():
    xs = {"m0": dump_row("m0")}
    rows = [("u1", "A;B"), ("m0", run_list(xs["m0"])), ("u2", "C")]
    out, _ = S.rebuild(rows, xs, NEW)
    assert out[0] == rows[0] and out[2] == rows[2]


def test_a_list_the_default_point_does_not_reproduce_is_refused():
    x = dump_row("m0")
    bad = x["top25"][::-1]
    with pytest.raises(ValueError, match="does not reproduce"):
        S.rebuild([("m0", ";".join(bad))], {"m0": x}, NEW)


def _own(tmp_path, sets, broken=None):
    own = tmp_path / "own"
    for j, s in enumerate(sets):
        d = own / f"src@{s}"
        d.mkdir(parents=True)
        xs = [dump_row(f"{s}{i}", seed=10 * j + i) for i in range(5)]
        lines = ["molecule_id,smiles"] + [f"{x['mid']},{run_list(x)}" for x in xs] + [f"{s}u,A;B;C"]
        if s == broken:
            lines[1] = f"{xs[0]['mid']},{';'.join(xs[0]['top25'][::-1])}"
        (d / "submission.csv").write_text("\n".join(lines) + "\n")
        (d / "neon17_dump.json").write_text(json.dumps(dict(alpha_jn=0.45, w_log=0.31, rrf_alpha=0.25, rows=xs)))
    return own


def test_main_writes_every_set(tmp_path):
    own = _own(tmp_path, ("a", "b"))
    assert S.main(["neonset.py", "src", "new", "0.85", "0.6", "0.25", "SETS=a,b", f"OWN={own}"]) == 0
    for s in ("a", "b"):
        new = (own / f"new@{s}" / "submission.csv").read_text().splitlines()
        old = (own / f"src@{s}" / "submission.csv").read_text().splitlines()
        assert new[0] == old[0] and len(new) == len(old)
        assert new[-1] == old[-1]  # the molecule without a dump
        info = json.loads((own / f"new@{s}" / "neonset.json").read_text())
        assert info["point"] == [0.85, 0.6, 0.25] and info["src"] == "src"


def test_main_at_the_default_point_copies_byte_for_byte(tmp_path):
    own = _own(tmp_path, ("a",))
    assert S.main(["neonset.py", "src", "same", "0.45", "0.31", "0.25", "SETS=a", f"OWN={own}"]) == 0
    assert (own / "same@a" / "submission.csv").read_bytes() == (own / "src@a" / "submission.csv").read_bytes()


def test_main_writes_nothing_when_one_set_does_not_reproduce(tmp_path):
    own = _own(tmp_path, ("a", "b"), broken="b")
    with pytest.raises(SystemExit):
        S.main(["neonset.py", "src", "new", "0.85", "0.6", "0.25", "SETS=a,b", f"OWN={own}"])
    assert not (own / "new@a").exists() and not (own / "new@b").exists()


def test_main_refuses_an_existing_destination(tmp_path):
    own = _own(tmp_path, ("a",))
    (own / "new@a").mkdir()
    with pytest.raises(SystemExit):
        S.main(["neonset.py", "src", "new", "0.85", "0.6", "0.25", "SETS=a", f"OWN={own}"])


def test_main_refuses_a_dump_not_taken_at_the_default_point(tmp_path):
    own = _own(tmp_path, ("a",))
    p = own / "src@a" / "neon17_dump.json"
    d = json.loads(p.read_text())
    d["w_log"] = 0.6
    p.write_text(json.dumps(d))
    with pytest.raises(SystemExit):
        S.main(["neonset.py", "src", "new", "0.85", "0.6", "0.25", "SETS=a", f"OWN={own}"])
    assert not (own / "new@a").exists()
