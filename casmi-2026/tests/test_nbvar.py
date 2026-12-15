import json, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nbvar as N


def nb(tmp_path):
    p = tmp_path / "a.ipynb"
    json.dump(
        {
            "cells": [
                {"cell_type": "markdown", "source": ["PHYSICAL = True\n"]},
                {
                    "cell_type": "code",
                    "source": [
                        "VARIANT = 'CUSTOM'\n",
                        "PHYSICAL = True\n",
                        "x = 1\n",
                    ],
                },
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        },
        open(p, "w"),
    )
    return p


def test_replaces_whole_code_lines_once(tmp_path):
    p = nb(tmp_path)
    o = tmp_path / "b.ipynb"
    N.apply(
        p,
        o,
        [
            "PHYSICAL = True=>PHYSICAL = False",
            "VARIANT = 'CUSTOM'=>VARIANT = 'V3'",
        ],
    )
    c = json.load(open(o))["cells"]
    assert c[1]["source"] == [
        "VARIANT = 'V3'\n",
        "PHYSICAL = False\n",
        "x = 1\n",
    ] and c[0]["source"] == ["PHYSICAL = True\n"]


def test_refuses_missing_or_ambiguous_or_partial(tmp_path):
    p = nb(tmp_path)
    o = tmp_path / "b.ipynb"
    with pytest.raises(ValueError):
        N.apply(
            p, o, ["PHYSICAL = Tru=>PHYSICAL = False"]
        )  # must be a whole line
    with pytest.raises(ValueError):
        N.apply(p, o, ["NOPE = 1=>NOPE = 2"])
    with pytest.raises(ValueError):
        N.apply(p, o, ["no arrow"])
    assert not o.exists()


def test_variants_file(tmp_path):
    f = tmp_path / "v.tsv"
    f.write_text("# c\nv_phys0\tPHYSICAL = True=>PHYSICAL = False\nctl\t\n")
    assert N.variants(f) == {
        "v_phys0": ["PHYSICAL = True=>PHYSICAL = False"],
        "ctl": [],
    }
