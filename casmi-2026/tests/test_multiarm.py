"""11-24 H-MULTIARM: tools/multiarm.py on a toy notebook (cell 0 config, cell 1 = the 'pipeline', cells 2-3 post-processing on files)."""

import json, os, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import multiarm as MA

CELLS = [
    "A = 1\nK = 10\nB = 3\n",
    "import time\nNB_T0 = time.time()\nPRE = 5 + B\n",
    "X = A * 100 + PRE\nopen('submission.csv', 'w').write(f'molecule_id,smiles\\nm,{X}\\n')\nSTATE = [X]\n",
    "_Q = 2\nY = int(open('submission.csv').read().split(',')[-1]) + _Q + K + len(STATE)\n"
    "open('submission.csv', 'w').write(f'molecule_id,smiles\\nm,{Y}\\n')\nSTATE.append(Y)\nopen('extra.txt', 'a').write('x')\n",
]


def toy(tmp_path):
    p = tmp_path / "in.ipynb"
    json.dump(
        {
            "cells": [{"cell_type": "markdown", "source": ["# t\n"]}]
            + [
                {
                    "cell_type": "code",
                    "source": c.splitlines(True),
                    "metadata": {},
                    "outputs": [],
                    "execution_count": None,
                }
                for c in CELLS
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        },
        open(p, "w"),
    )
    return p


def run(nb_path, cwd, tmp):
    nb = json.load(open(nb_path))
    old = os.getcwd()
    os.chdir(cwd)
    os.environ["MA_TMP"] = str(tmp)
    g = {}
    try:
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                exec(compile("".join(c["source"]), "cell", "exec"), g)
    finally:
        os.chdir(old)


def sub(d, name):
    return int(
        open(d / "arms" / f"sub_{name}.csv").read().strip().split(",")[-1]
    )


def test_arms_diverge_restore_files_and_globals(tmp_path):
    arms = tmp_path / "arms.tsv"
    arms.write_text(
        "a1\tA = 1=>A = 2\nq3\t_Q = 2=>_Q = 3\nk0\tK = 10=>K = 0\nrep\t@2\n"
    )
    out = tmp_path / "out.ipynb"
    P = MA.build(toy(tmp_path), out, arms, post=2)
    assert (
        {k: v[0] for k, v in P.items()}
        == {"a1": 2, "q3": 3, "k0": 3, "rep": 2}
        and P["a1"][1] is not None
        and P["q3"][1] is None
    )
    w = tmp_path / "work"
    w.mkdir()
    run(out, w, tmp_path / "ma")
    # base: X = 108, Y = 108 + 2 + 10 + 1 = 121; a1: X = 208 -> 221; q3: 122; k0: 111; rep = base (the replay reproduces it)
    assert (
        sub(w, "base"),
        sub(w, "a1"),
        sub(w, "q3"),
        sub(w, "k0"),
        sub(w, "rep"),
    ) == (121, 221, 122, 111, 121)
    assert (
        open(w / "submission.csv").read().strip().endswith(",121")
    )  # the notebook's own result = base
    r = json.load(open(w / "arms" / "arms_report.json"))
    assert set(r) == {"base", "a1", "q3", "k0", "rep"}
    assert (
        all(c["ok"] for v in r.values() for c in v["cells"])
        and not (tmp_path / "ma" / "snap2").exists()
    )


def test_refuses_names_the_pipeline_reads_and_bad_edits(tmp_path):
    arms = tmp_path / "arms.tsv"
    out = tmp_path / "o.ipynb"
    for line in (
        "b\tB = 3=>B = 4\n",
        "x\tNOPE = 1=>NOPE = 2\n",
        "base\tA = 1=>A = 2\n",
        "e\t\n",
        "p\tPRE = 5 + B=>PRE = 6\n",
        "f\t@1\n",
    ):
        arms.write_text(line)
        with pytest.raises(ValueError):
            MA.build(toy(tmp_path), out, arms, post=2)
    assert not out.exists()


def test_failing_arm_is_reported_and_others_continue(tmp_path):
    arms = tmp_path / "arms.tsv"
    arms.write_text("bad\t_Q = 2=>_Q = 1 / 0\nq3\t_Q = 2=>_Q = 3\n")
    out = tmp_path / "out.ipynb"
    MA.build(toy(tmp_path), out, arms, post=2)
    w = tmp_path / "w"
    w.mkdir()
    run(out, w, tmp_path / "ma")
    r = json.load(open(w / "arms" / "arms_report.json"))
    assert not all(c["ok"] for c in r["bad"]["cells"]) and sub(w, "q3") == 122
