"""12-09 H-PCLOUD: tools/pc_post.py (the point-cloud post cell) re-ranks as exp/2026-12-09/pc_cv.py does."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]

import pc_post as Q  # noqa: E402
import pcfwd as P  # noqa: E402


def test_rerank_idx_matches_the_registered_score():
    keys = ["a", "b", "c", "d"]
    assert Q.rerank_idx(keys, {"a": 0.1}, 8.0) == [0, 1, 2, 3]  # fewer than 2 with a cosine: left alone
    assert Q.rerank_idx(keys, {"a": 0.1, "b": 0.9}, 0) == [0, 1, 2, 3]
    # median of (0.1, 0.9) = 0.5: a -> -0 + 8 * -0.4 = -3.2, b -> -log 2 + 3.2, c -> -log 3, d -> -log 4
    assert Q.rerank_idx(keys, {"a": 0.1, "b": 0.9}, 8.0) == [1, 2, 3, 0]
    assert Q.rerank_idx(keys, {"a": 0.5, "b": 0.5}, 8.0) == [0, 1, 2, 3]


def test_top_peaks_is_the_training_preparation():
    sys.path[:0] = [str(ROOT / "tools")]
    from specs import top_peaks

    rng = np.random.default_rng(0)
    mz, it = np.sort(rng.uniform(50, 400, 100)), rng.uniform(0, 1, 100)
    a, b = Q.top_peaks(mz, it, 300.0), top_peaks(mz, it, 300.0, 64)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def _test_frame():
    return pd.DataFrame(dict(
        molecule_id=["m1", "m1", "m2", "m4"], spectrum_id=["s1", "s2", "s3", "s4"],
        ms2_mzs=[[29.0, 31.0, 45.0], [27.0, 45.0], [43.0, 60.0], [12.0]],
        ms2_normalized_intensities=[[1.0, 0.4, 0.8], [0.2, 1.0], [1.0, 0.5], [1.0]],
        base_peak_intensity=[1.0, 1.0, 1.0, 1.0],
        adduct=["[M+H]+", "[M+Na]+", "[M-H]-", "[M+X]+"], ionization_mode=["positive", "positive", "negative", "positive"],
        instrument_type=["timsTOF", "Orbitrap", "timsTOF", "QTOF"], precursor_mz=[47.05, 69.03, 59.01, 13.0],
        collision_energy_orig=[None] * 4, collision_energy_ev=[[20.0, 40.0], None, [10.0], []],
        collision_energy_orig_units=[None] * 4))


def test_queries_of_test_reads_adduct_mode_instrument_and_energy():
    q = Q.queries_of_test(_test_frame(), P)
    assert sorted(q) == ["m1", "m2", "m4"] and len(q["m1"]) == 2
    a, b = q["m1"]
    assert (a[3], a[4], a[5], a[6]) == (0, 0, 0, 30.0)
    assert (b[3], b[4], b[5]) == (4, 0, 2) and np.isnan(b[6])
    c = q["m2"][0]
    assert (c[3], c[4], c[6]) == (6, 1, 10.0)
    assert q["m4"][0][3] == -1 and q["m4"][0][5] == 1 and np.isnan(q["m4"][0][6])


def test_run_end_to_end_on_a_tiny_model(tmp_path):
    import torch

    torch.manual_seed(0)
    work, inp, ddir = tmp_path / "working", tmp_path / "input", tmp_path / "input" / "casmi-pcfwd"
    comp = inp / "enveda-casmi26-molecule-id-mass-spectra"
    for d in (work, comp, ddir):
        d.mkdir(parents=True)
    _test_frame().to_parquet(comp / "test.parquet")
    shutil.copy(ROOT / "tools/pcfwd.py", ddir / "pcfwd.py")
    m = P.build_model(d=32, layers=1, groups=4, arm="full", hidden=64)
    torch.save(dict(cfg=m.cfg, state=m.state_dict()), ddir / "model.pt")
    (ddir / "pc_choice.json").write_text(json.dumps(dict(tag="t", arm="full", w=8.0)))
    sub = pd.DataFrame(dict(molecule_id=["m1", "m2", "m3"],
                            smiles=["CCO;COC;CC(=O)O;OCC=O;not_a_smiles", "CC(=O)O", "CCN;CCC"]))
    sub.to_csv(work / "submission.csv", index=False)
    msg = Q.run(str(work), str(inp), str(ddir), dev="cpu", procs=0, bs=4)
    assert msg.startswith("applied: ")
    out = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
    assert list(out.molecule_id) == ["m1", "m2", "m3"]
    assert sorted(out.smiles[0].split(";")) == sorted(sub.smiles[0].split(";"))
    assert out.smiles[1] == "CC(=O)O" and out.smiles[2] == "CCN;CCC"  # one candidate; a molecule without spectra
    audit = json.loads((work / "pcfwd_audit.json").read_text())
    # CC(=O)O is in both lists: 5 unique SMILES of the molecules with spectra, 4 readable
    assert audit["molecules"] == 3 and audit["candidates"] == 5 and audit["with_cloud"] == 4 and audit["pairs"] == 4 * 2 + 1
    assert audit["lists_with_2"] == 1 and audit["tag"] == "t" and audit["dev"] == "cpu" and not audit["amp"]
    before = pd.read_csv(work / "submission_before_pcfwd.csv", dtype=str, keep_default_na=False)
    assert list(before.smiles) == list(sub.smiles)


def test_run_raises_before_writing_without_a_choice(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    pd.DataFrame(dict(molecule_id=["m1"], smiles=["CCO"])).to_csv(work / "submission.csv", index=False)
    with pytest.raises(FileNotFoundError):
        Q.run(str(work), str(tmp_path), str(tmp_path / "missing"), dev="cpu", procs=0)
    assert not (work / "submission_before_pcfwd.csv").exists()
