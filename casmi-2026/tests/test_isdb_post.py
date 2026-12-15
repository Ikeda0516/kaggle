"""12-09 H-ISDB: tools/isdb_post.py, the notebook's last cell, re-ranks the final 25 as exp/2026-12-09/isdb_cv.py did in the CV."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "exp/2026-12-09"), str(ROOT / "exp/2026-12-08")]

import isdb_cv as C  # noqa: E402
import isdb_post as P  # noqa: E402

pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402


def k14(s):
    return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(Chem.MolFromSmiles(s)))[:14]


def make(tmp_path, lists, isdb_rows, write_isdb=True):
    work, inp = tmp_path / "working", tmp_path / "input"
    (inp / "enveda-casmi26-molecule-id-mass-spectra").mkdir(parents=True)
    (inp / "isdb").mkdir()
    work.mkdir()
    pd.DataFrame(dict(molecule_id=list(lists), smiles=[";".join(v) for v in lists.values()])).to_csv(
        work / "submission.csv", index=False)
    q = dict(mz=[50.0, 60.0, 70.0], it=[1.0, 0.5, 0.25])
    pd.DataFrame([dict(molecule_id=m, precursor_mz=100.0, ionization_mode="positive", adduct="[M+H]+",
                       ms2_mzs=q["mz"], ms2_normalized_intensities=q["it"]) for m in lists]).to_parquet(
        inp / "enveda-casmi26-molecule-id-mass-spectra" / "test.parquet")
    if write_isdb:
        pd.DataFrame(isdb_rows).to_parquet(inp / "isdb" / "isdb_spectra.parquet")
    return work, inp, q


def row(smiles, mz, it, pol="pos"):
    k = k14(smiles)
    return dict(inchikey14=k, inchikey_file=k + "-UHFFFAOYSA-N", polarity=pol, mz=mz, intensity=it)


def test_rerank_order_is_the_cv_rule():
    keys = ["a", "b", "c", "d"]
    cos = {"a": 0.1, "c": 0.9, "d": 0.1}
    for w in (0.5, 0.6, 2.0, 8.0):
        assert [keys[i] for i in P.rerank_idx(keys, cos, w)] == C.rerank(keys, cos, w)
    assert [keys[i] for i in P.rerank_idx(keys, {"a": 0.5, "c": 0.5}, 8.0, "zero")] == C.rerank(
        keys, {"a": 0.5, "c": 0.5}, 8.0, "zero")


def test_run_moves_the_matching_candidate_to_the_top(tmp_path):
    lists = {"m1": ["CO", "CCCO", "CCO"], "m2": ["CCO", "CO"]}
    rows = [row("CO", [10.0, 20.0], [1.0, 1.0]), row("CCO", [50.0, 60.0, 70.0], [1.0, 0.5, 0.25])]
    work, inp, _ = make(tmp_path, lists, rows)
    msg = P.run(str(work), str(inp), w=8.0)
    assert msg.startswith("applied")
    out = pd.read_csv(work / "submission.csv", dtype=str)
    got = dict(zip(out.molecule_id, out.smiles))
    # m1: CO cos 0 (present), CCO cos 1, median 0.5 -> CCO first, CO (-4) last
    assert got["m1"] == "CCO;CCCO;CO"
    # m2: CCO already first
    assert got["m2"] == "CCO;CO"
    before = pd.read_csv(work / "submission_before_post.csv", dtype=str)
    assert list(before.smiles) == ["CO;CCCO;CCO", "CCO;CO"]
    audit = json.loads((work / "isdb_audit.json").read_text())
    assert audit["lists_with_2"] == 2 and audit["new_rank1"] == 1 and audit["moved"] == 1


def test_run_leaves_lists_with_one_spectrum_alone(tmp_path):
    lists = {"m1": ["CO", "CCCO", "CCO"]}
    rows = [row("CCO", [50.0, 60.0, 70.0], [1.0, 0.5, 0.25])]
    work, inp, _ = make(tmp_path, lists, rows)
    P.run(str(work), str(inp), w=8.0)
    out = pd.read_csv(work / "submission.csv", dtype=str)
    assert list(out.smiles) == ["CO;CCCO;CCO"]


def test_run_ignores_the_other_polarity(tmp_path):
    lists = {"m1": ["CO", "CCCO", "CCO"]}
    rows = [row("CO", [10.0, 20.0], [1.0, 1.0]), row("CCO", [50.0, 60.0, 70.0], [1.0, 0.5, 0.25], pol="neg")]
    work, inp, _ = make(tmp_path, lists, rows)
    P.run(str(work), str(inp), w=8.0)
    out = pd.read_csv(work / "submission.csv", dtype=str)
    # CCO has only a negative spectrum: not present for a positive query -> one candidate with a spectrum -> unchanged
    assert list(out.smiles) == ["CO;CCCO;CCO"]


def test_run_raises_without_the_library_and_writes_nothing(tmp_path):
    lists = {"m1": ["CO", "CCCO", "CCO"]}
    work, inp, _ = make(tmp_path, lists, [], write_isdb=False)
    with pytest.raises(FileNotFoundError):
        P.run(str(work), str(inp))
    assert not (work / "submission_before_post.csv").exists()
    assert list(pd.read_csv(work / "submission.csv", dtype=str).smiles) == ["CO;CCCO;CCO"]


def test_run_keeps_strings_and_cuts_at_25(tmp_path):
    smis = ["C" * (i + 1) + "O" for i in range(27)]
    lists = {"m1": smis}
    rows = [row(smis[0], [10.0, 20.0], [1.0, 1.0]), row(smis[26], [50.0, 60.0, 70.0], [1.0, 0.5, 0.25]),
            row(smis[3], [50.0, 60.0, 70.0], [1.0, 0.5, 0.25])]
    work, inp, _ = make(tmp_path, lists, rows)
    P.run(str(work), str(inp), w=8.0)
    got = pd.read_csv(work / "submission.csv", dtype=str).smiles[0].split(";")
    assert len(got) == 25 and sorted(got) == sorted(smis[:25])
    # smis[26] is beyond 25 and never comes back; smis[3] (cos 1, median of {0, 1} = 0.5) moves to the top
    assert got[0] == smis[3]
