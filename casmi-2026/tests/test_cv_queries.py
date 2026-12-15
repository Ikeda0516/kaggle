"""tools/cv_queries.py: the query sets and library masks of Trust CV v0 (PLAN.md, registered 11-16 before any result)."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cv_queries as cq


def toy():
    rows = []
    for i in range(
        30
    ):  # 30 structures with Q-TOF spectra and orbitrap spectra
        k = f"K{i:02d}"
        for j in range(7):
            rows.append(
                dict(
                    ingest_lib="gnps",
                    instrument_type="LC-ESI-QTOF",
                    ik14c=k,
                    adduct="[M+H]+",
                )
            )
        rows.append(
            dict(
                ingest_lib="gnps",
                instrument_type="LC-ESI-QTOF",
                ik14c=k,
                adduct="[2M+Na]+",
            )
        )  # not a test adduct
        rows.append(
            dict(
                ingest_lib="pluskal_ms2",
                instrument_type="Orbitrap",
                ik14c=k,
                adduct="[M+H]+",
            )
        )
    for i in range(5):  # Q-TOF only: no other instrument -> never in B
        rows.append(
            dict(
                ingest_lib="riken",
                instrument_type="QTOF",
                ik14c=f"Q{i}",
                adduct="[M+H]+",
            )
        )
    for i in range(4):  # np-examples (A), also measured elsewhere
        rows.append(
            dict(
                ingest_lib="enveda-np-examples",
                instrument_type="timsTOF",
                ik14c=f"K{i:02d}",
                adduct="[M-H]-",
            )
        )
    rows.append(
        dict(
            ingest_lib="enveda-180",
            instrument_type="timsTOF",
            ik14c="E0",
            adduct="[M+H]+",
        )
    )
    return pd.DataFrame(rows)


def test_query_set_a_is_all_np_examples():
    t = toy()
    a = cq.queries_a(t)
    assert sorted(a.row) == sorted(
        t.index[t.ingest_lib == "enveda-np-examples"]
    ) and set(a.ik14c) == {"K00", "K01", "K02", "K03"}
    assert (a.mol == "A_" + a.ik14c).all()


def test_query_set_b_rules():
    t = toy()
    a = cq.queries_a(t)
    b = cq.queries_b(t, n_struct=10, per_mol=5, seed=0, exclude=set(a.ik14c))
    assert b.ik14c.nunique() == 10 and not (
        set(b.ik14c) & set(a.ik14c)
    )  # disjoint from A
    assert not set(b.ik14c) & {
        f"Q{i}" for i in range(5)
    }  # needs another instrument
    assert (
        set(t.loc[b.row, "adduct"]) <= cq.TEST_ADDUCTS
        and b.groupby("mol").size().max() <= 5
    )
    assert (
        t.loc[b.row, "instrument_type"].str.lower().str.contains("tof").all()
    )
    b2 = cq.queries_b(t, n_struct=10, per_mol=5, seed=0, exclude=set(a.ik14c))
    assert b.equals(b2)  # fixed by the seed


def test_library_masks():
    t = toy()
    a = cq.queries_a(t)
    s1 = cq.library_mask(t, a, "S1")
    s2 = cq.library_mask(t, a, "S2")
    assert not s1[a.row].any() and s1.sum() == len(t) - len(
        a
    )  # S1: only the query spectra leave
    assert (
        t.loc[s1 & t.ik14c.isin(a.ik14c), "ingest_lib"] != "enveda-np-examples"
    ).all() and (s1 & t.ik14c.isin(a.ik14c)).any()
    assert (
        not (s2 & t.ik14c.isin(a.ik14c)).any()
        and s2.sum() == (~t.ik14c.isin(a.ik14c)).sum()
    )  # S2: the structures leave
