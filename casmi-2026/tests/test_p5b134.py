"""tools/p5b134.py: p5d1 fused with b134's list (PLAN.md H-ALLNB-HOLD).

Written before the tool. The fusion must equal casmi.allnb.fuse in the
metric's key space (the numbers of H-ALLNB-HOLD), the notebook must keep
p5d1 on any failure, and b134 must run apart from the chain's files.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "src"))

import p5b134  # noqa: E402
from casmi import allnb  # noqa: E402


def keyer(s):
    """A fake key: the text without '@' and in upper case; 'X' is bad."""
    if not isinstance(s, str) or s.startswith("X"):
        return None
    return s.replace("@", "").upper()[:14]


def test_fusion_equals_the_screening_in_key_space():
    base = {"m1": ["a", "b", "c", "d"], "m2": ["e", "f"]}
    other = {"m1": ["c", "x", "a"], "m2": ["g"]}
    for k, w in [(1, 1.6), (5, 1.6), (20, 0.05), (5, 0.4)]:
        got = p5b134.fuse_lists(base, other, k, w, key=keyer)
        kb = {m: [keyer(s) for s in g] for m, g in base.items()}
        ko = {m: [keyer(s) for s in g] for m, g in other.items()}
        want = allnb.fuse(kb, ko, k, w)
        assert {m: [keyer(s) for s in g] for m, g in got.items()} == want


def test_the_same_structure_written_twice_counts_once():
    base = {"m1": ["a", "b@", "B"]}
    other = {"m1": ["b"]}
    got = p5b134.fuse_lists(base, other, 5, 1.6, key=keyer)
    assert got["m1"] == ["b@", "a"]  # base's text is kept for a shared key


def test_unreadable_guesses_are_skipped_and_a_lost_list_is_kept():
    base = {"m1": ["Xbad", "a"], "m2": ["Xonly"], "m3": ["Xa", "Xb"]}
    other = {"m1": ["Xno", "c"], "m3": ["d", "e"]}
    got = p5b134.fuse_lists(base, other, 5, 0.05, key=keyer)
    assert got["m1"] == ["a", "c"]
    assert got["m2"] == ["Xonly"]  # nothing readable anywhere: as it was
    assert got["m3"] == ["d", "e"]  # as allnb.fuse: the other list
    kb = {m: [keyer(s) for s in g] for m, g in base.items()}
    ko = {m: [keyer(s) for s in g] for m, g in other.items()}
    want = allnb.fuse(kb, ko, 5, 0.05)
    assert [keyer(s) for s in got["m3"]] == want["m3"]


def test_at_most_25_and_molecules_of_the_base_only():
    base = {"m1": [f"b{i}" for i in range(30)]}
    other = {"m1": [f"o{i}" for i in range(30)], "zz": ["q"]}
    got = p5b134.fuse_lists(base, other, 5, 1.6, key=keyer)
    assert list(got) == ["m1"] and len(got["m1"]) == 25


def write_sub(path, lists):
    pd.DataFrame(
        dict(molecule_id=list(lists), smiles=[";".join(g) for g in lists.values()])
    ).to_csv(path, index=False)


def test_the_command_writes_a_valid_file(tmp_path):
    b, o, out = tmp_path / "b.csv", tmp_path / "o.csv", tmp_path / "out.csv"
    write_sub(b, {"m1": ["CCO", "CCN"], "m2": ["c1ccccc1O"]})
    write_sub(o, {"m1": ["NCC", "CC(=O)O"]})
    rc = subprocess.run(
        [sys.executable, str(REPO / "tools/p5b134.py"), "fuse", str(b),
         str(o), str(out), "5", "1.6"],
        capture_output=True, text=True, timeout=300,
    )
    assert rc.returncode == 0, rc.stderr
    s = pd.read_csv(out)
    assert list(s.molecule_id) == ["m1", "m2"]
    m1 = s.smiles[0].split(";")
    # CCN and NCC are one structure: it leads (in both lists).
    assert m1[0] == "CCN" and "CC(=O)O" in m1 and len(m1) == 3
    assert s.smiles[1] == "c1ccccc1O"


def test_the_output_has_the_base_rows_whatever_the_other_has(tmp_path):
    b, o, out = tmp_path / "b.csv", tmp_path / "o.csv", tmp_path / "out.csv"
    write_sub(b, {"m1": ["CCO"], "m2": ["CCN"]})
    pd.DataFrame(dict(molecule_id=["m1"], smiles=["CCO"])).to_csv(b, index=False)
    write_sub(o, {"m1": ["CCN"]})
    # The base itself is the reference: fewer rows in the base is fine,
    # but the output always has the base's rows in the base's order.
    rc = subprocess.run(
        [sys.executable, str(REPO / "tools/p5b134.py"), "fuse", str(b),
         str(o), str(out), "5", "1.6"],
        capture_output=True, text=True, timeout=300,
    )
    assert rc.returncode == 0
    assert list(pd.read_csv(out).molecule_id) == ["m1"]


def test_the_b134_source_is_moved_off_the_working_folder():
    src = (
        "import glob, os\n"
        "x = glob.glob('/kaggle/input/**/pool_meta.parquet', recursive=True)\n"
        "os.makedirs('/kaggle/working/ice_work', exist_ok=True)\n"
        "open('/kaggle/working/pc_runner.py', 'w')\n"
    )
    out = p5b134.b134_script(src, "/tmp/b134w")
    assert "/kaggle/working" not in out.split(p5b134.PRELUDE_END, 1)[1]
    assert "/tmp/b134w/ice_work" in out


def test_the_prelude_hides_the_chains_copies(tmp_path, monkeypatch):
    root = tmp_path / "input"
    for d in (
        "datasets/ahmedberatozer/casmi26-v2-pool",
        "datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-"
        "assets/casmi26-v2-pool",
        "datasets/sanpier/catalogue-experiment-saner/panel",
        "competitions/x",
    ):
        (root / d).mkdir(parents=True)
    (root / "datasets/ahmedberatozer/casmi26-v2-pool/pool_meta.parquet").touch()
    (
        root / "datasets/dmitriigluzdov/casmi26-attributed-v4g-"
        "reproduction-assets/casmi26-v2-pool/pool_meta.parquet"
    ).touch()
    (root / "datasets/sanpier/catalogue-experiment-saner/panel/"
     "test.parquet").touch()
    (root / "competitions/x/test.parquet").touch()
    code = p5b134.b134_script(
        "import glob, json\n"
        f"a = glob.glob('{root}/**/pool_meta.parquet', recursive=True)\n"
        f"b = glob.glob('{root}/**/test.parquet', recursive=True)\n"
        "print(json.dumps([a, b]))\n",
        str(tmp_path / "w"),
        input_root=str(root),
    )
    f = tmp_path / "run.py"
    f.write_text(code)
    r = subprocess.run([sys.executable, str(f)], capture_output=True,
                       text=True, timeout=60)
    a, b = json.loads(r.stdout.strip().splitlines()[-1])
    assert len(a) == 1 and "ahmedberatozer" in a[0]
    assert len(b) == 1 and "competitions" in b[0]


def test_the_notebook_keeps_the_chain_and_adds_two_cells(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    nb = dict(
        cells=[dict(cell_type="code", execution_count=None, id="a",
                    metadata={}, outputs=[], source="print(1)")],
        metadata={}, nbformat=4, nbformat_minor=5,
    )
    (base / "x.ipynb").write_text(json.dumps(nb))
    meta = dict(id="u/x", title="x", code_file="x.ipynb",
                dataset_sources=["a/b", "metric/rdkit-2026-3-3-wheel"],
                kernel_sources=["k/s"], enable_gpu=True,
                enable_internet=False)
    (base / "kernel-metadata.json").write_text(json.dumps(meta))
    b134 = tmp_path / "b134.ipynb"
    b134.write_text(json.dumps(dict(nb, cells=[dict(
        nb["cells"][0], source="print('b134')")])))
    out = tmp_path / "out"
    p5b134.build(base, b134, ["a/b", "c/d"], out, "casmi-own-p5b134",
                 user="ikeda0516", k=5, w=1.6)
    m = json.loads((out / "kernel-metadata.json").read_text())
    assert m["id"] == "ikeda0516/casmi-own-p5b134" and m["is_private"]
    assert m["dataset_sources"] == ["a/b", "metric/rdkit-2026-3-3-wheel",
                                    "c/d"]
    assert m["kernel_sources"] == ["k/s"] and not m["enable_internet"]
    cells = json.loads((out / m["code_file"]).read_text())["cells"]
    assert len(cells) == 3 and cells[0]["source"] == "print(1)"
    for c in cells[1:]:
        compile(c["source"], "cell", "exec")
    assert "submission_p5d1.csv" in cells[1]["source"]
    assert '"5", "1.6"' in cells[2]["source"]


def test_the_cells_keep_p5d1_when_b134_fails(tmp_path):
    work = tmp_path / "working"
    work.mkdir()
    write_sub(work / "submission.csv", {"m1": ["CCO", "CCN"]})
    run_cell, fuse_cell = p5b134.cells("raise SystemExit(3)", 5, 1.6,
                                       working=str(work),
                                       scratch=str(tmp_path / "w"))
    g = {"NB_T0": __import__("time").time()}
    exec(run_cell, g)
    exec(fuse_cell, g)
    s = pd.read_csv(work / "submission.csv")
    assert s.smiles[0] == "CCO;CCN"
    assert (work / "submission_p5d1.csv").exists()


def test_the_cells_fuse_when_b134_writes_its_list(tmp_path):
    work = tmp_path / "working"
    work.mkdir()
    write_sub(work / "submission.csv", {"m1": ["CCO", "CCN"]})
    b134 = (
        "import pandas as pd\n"
        "pd.DataFrame(dict(molecule_id=['m1'], smiles=['NCC;CC#N']))"
        ".to_csv('submission.csv', index=False)\n"
    )
    run_cell, fuse_cell = p5b134.cells(b134, 5, 1.6, working=str(work),
                                       scratch=str(tmp_path / "w"))
    g = {"NB_T0": __import__("time").time()}
    exec(run_cell, g)
    exec(fuse_cell, g)
    s = pd.read_csv(work / "submission.csv")
    assert s.smiles[0].split(";") == ["CCN", "CC#N", "CCO"]


def test_no_time_left_keeps_p5d1(tmp_path):
    work = tmp_path / "working"
    work.mkdir()
    write_sub(work / "submission.csv", {"m1": ["CCO"]})
    b134 = (
        "import pandas as pd\n"
        "pd.DataFrame(dict(molecule_id=['m1'], smiles=['CCN']))"
        ".to_csv('submission.csv', index=False)\n"
    )
    run_cell, fuse_cell = p5b134.cells(b134, 5, 1.6, working=str(work),
                                       scratch=str(tmp_path / "w"))
    g = {"NB_T0": __import__("time").time() - 8.9 * 3600}
    exec(run_cell, g)
    exec(fuse_cell, g)
    assert pd.read_csv(work / "submission.csv").smiles[0] == "CCO"


def test_the_fallback_list_of_b134_is_not_fused(tmp_path):
    b, o, out = tmp_path / "b.csv", tmp_path / "o.csv", tmp_path / "out.csv"
    write_sub(b, {"m1": ["CCN", "CCCl"], "m2": ["CCCl"]})
    write_sub(o, {"m1": ["CCO"], "m2": ["CCO", "CCN"]})
    rc = subprocess.run(
        [sys.executable, str(REPO / "tools/p5b134.py"), "fuse", str(b),
         str(o), str(out), "5", "1.6"],
        capture_output=True, text=True, timeout=300,
    )
    assert rc.returncode == 0, rc.stderr
    s = pd.read_csv(out)
    assert s.smiles[0] == "CCN;CCCl"  # ['CCO'] alone is b134's "no list"
    assert s.smiles[1].split(";")[0] == "CCO"  # a real list is fused


def test_read_sub_is_the_screenings_reading(tmp_path):
    f = tmp_path / "s.csv"
    pd.DataFrame(dict(molecule_id=["m1", "m1", "m2"],
                      smiles=[";".join(["C"] * 24 + ["", "CC", "CCC"]),
                              "N", "O; ;P"])).to_csv(f, index=False)
    got = p5b134.read_sub(f)
    assert got["m1"] == ["C"] * 24  # 25 first, then the blanks go
    assert got["m2"] == ["O", "P"]
    assert p5b134.ik14("C" * 2000) is None


def test_the_key_cache_has_no_names_of_its_own():
    assert p5b134.ik14("taut") is None
    assert p5b134.ik14("CCO") == p5b134.ik14("OCC")


def test_many_keys_with_a_few_processes():
    texts = [f"C{'C' * (i % 40)}O" for i in range(2500)] + ["bad("]
    p5b134._KEYS.clear()
    p5b134.warm(texts, procs=2)
    assert p5b134._KEYS["bad("] is None
    assert p5b134._KEYS["CO"] == p5b134.ik14("OC")


def test_the_chain_only_list_hides_the_old_rdkit_but_not_the_prior():
    assert "casmi26-attributed-v4g-reproduction-assets" in p5b134.CHAIN_ONLY
    assert not any("popularity" in d for d in p5b134.CHAIN_ONLY)
    assert not any(d.startswith("ahmedberatozer") for d in p5b134.CHAIN_ONLY)


def test_a_b134_that_reports_a_failed_part_is_not_fused(tmp_path):
    work = tmp_path / "working"
    work.mkdir()
    write_sub(work / "submission.csv", {"m1": ["CCO", "CCN"]})
    b134 = (
        "import pandas as pd\n"
        "print('ICE FAILED -> ranker order kept: x')\n"
        "pd.DataFrame(dict(molecule_id=['m1'], smiles=['NCC']))"
        ".to_csv('submission.csv', index=False)\n"
    )
    run_cell, fuse_cell = p5b134.cells(b134, 5, 1.6, working=str(work),
                                       scratch=str(tmp_path / "w"))
    g = {"NB_T0": __import__("time").time()}
    exec(run_cell, g)
    exec(fuse_cell, g)
    assert pd.read_csv(work / "submission.csv").smiles[0] == "CCO;CCN"


def test_a_b134_past_its_time_is_killed_with_its_children(tmp_path):
    import time

    work = tmp_path / "working"
    work.mkdir()
    write_sub(work / "submission.csv", {"m1": ["CCO"]})
    pidf = tmp_path / "child.pid"
    b134 = (
        "import subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(300)'])\n"
        f"open({str(pidf)!r}, 'w').write(str(c.pid))\n"
        "time.sleep(300)\n"
    )
    run_cell, fuse_cell = p5b134.cells(
        b134, 5, 1.6, working=str(work), scratch=str(tmp_path / "w"),
        session_s=712, stop_before=6, need=1, fuse_before=0)
    # 700 s ago: before this process began, so its start time is not used
    g = {"NB_T0": time.time() - 700}
    t0 = time.time()
    exec(run_cell, g)
    exec(fuse_cell, g)
    assert time.time() - t0 < 60
    assert pd.read_csv(work / "submission.csv").smiles[0] == "CCO"
    child = int(pidf.read_text())
    time.sleep(1)
    gone = not Path(f"/proc/{child}").exists() or "Z" in Path(
        f"/proc/{child}/stat").read_text().split()[2]
    assert gone


def test_no_nb_t0_still_runs(tmp_path):
    work = tmp_path / "working"
    work.mkdir()
    write_sub(work / "submission.csv", {"m1": ["CCO", "CCN"]})
    b134 = (
        "import pandas as pd\n"
        "pd.DataFrame(dict(molecule_id=['m1'], smiles=['NCC']))"
        ".to_csv('submission.csv', index=False)\n"
    )
    run_cell, fuse_cell = p5b134.cells(b134, 5, 1.6, working=str(work),
                                       scratch=str(tmp_path / "w"))
    g = {"NB_T0": "not a time"}
    exec(run_cell, g)
    exec(fuse_cell, g)
    assert pd.read_csv(work / "submission.csv").smiles[0] == "CCN;CCO"


def test_the_prelude_makes_b134_the_first_to_go(tmp_path):
    code = p5b134.b134_script(
        "print(open('/proc/self/oom_score_adj').read().strip())\n",
        str(tmp_path))
    f = tmp_path / "run.py"
    f.write_text(code)
    r = subprocess.run([sys.executable, str(f)], capture_output=True,
                       text=True, timeout=60)
    assert r.stdout.strip() == "1000"
