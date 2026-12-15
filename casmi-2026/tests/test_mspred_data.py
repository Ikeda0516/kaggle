"""tools/mspred_data.py (11-20 H-ICEFT): train spectra -> the ms-pred dataset layout (labels.tsv, SIRIUS .ms text, split)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mspred_data as D


def test_ms_text_and_label_row():
    t = D.ms_text(
        288.1225, "[M+H]+", 30.4, [100.0, 288.2, 300.0], [0.5, 1.0, 0.1]
    )
    lines = t.strip().split("\n")
    assert (
        lines[0] == ">parentmass 288.1225"
        and lines[1] == ">ionization [M+H]+"
        and lines[2] == ""
        and lines[3] == ">collision 30"
    )
    assert (
        "mz inten" not in t and "300.0" not in t and len(lines) == 6
    )  # metadata, a blank, ">collision", 2 peaks (300 > parentmass + 1 dropped)
    assert all(
        len(l.split()) == 2 and float(l.split()[0]) > 0 for l in lines[4:]
    )
    r = D.label_row(
        "s1",
        "CCO",
        "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "C2H6O",
        "[M+H]+",
        30.0,
        47.0491,
    )
    assert (
        r["instrument"] == "QTOF"
        and r["collision_energies"] == "['30']"
        and r["dataset"] == "casmi_tims"
        and r["spec"] == "s1"
    )


def test_select_one_per_structure_and_excludes():
    df = pd.DataFrame(
        {
            "inchikey14": ["A", "A", "B", "C", "D"],
            "adduct": ["[M+H]+"] * 4 + ["[M+Na]+"],
            "instrument_type": ["timsTOF"] * 5,
            "collision_energy_ev": [[20.0], [40.0], [30.0], [30.0], [30.0]],
            "num_peaks": [10, 20, 5, 1, 9],
        }
    )
    s = D.select(df, exclude={"C"}, per_struct=1, min_peaks=3, seed=0)
    assert (
        set(s.inchikey14) == {"A", "B"} and len(s) == 2
    )  # C excluded, D not [M+H]+
    assert s[s.inchikey14 == "A"].num_peaks.iloc[0] in (10, 20)


def test_split_by_structure():
    keys = [f"K{i}" for i in range(200)]
    sp = D.split_keys(keys, val=0.05, test=0.02, seed=0)
    assert (
        set(sp.values()) == {"train", "val", "test"}
        and sum(v == "test" for v in sp.values()) >= 2
    )
    assert D.split_keys(keys, val=0.05, test=0.02, seed=0) == sp
