"""tools/pc_negs.py (11-18 H-FLARE-PC): a random sample of the PubChem tier as FLARE negatives (graphs, masses, evaluation keys removed)."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, cv2 as V, fprank as R, flare as L, pc_negs as N, gen_negs as GN
from test_pcrank import fake_tier
from test_fpmodel import fake_work


def test_draw_by_mass_stays_in_the_window_and_falls_back():
    pm = np.array([100.0, 100.0005, 100.001, 200.0, 200.001, 300.0])
    d = N.draw_by_mass(
        np.array([100.0, 200.0005, 250.0]),
        pm,
        3,
        np.random.default_rng(0),
        ppm=10.0,
    )
    assert d.shape == (3, 3) and set(d[0]) <= {0, 1, 2} and set(d[1]) <= {3, 4}
    assert set(d[2]) == {
        3,
        4,
        5,
    }  # nothing within 10 ppm of 250: the 3 nearest rows


def test_build_and_train_with_pubchem_negatives(tmp_path, monkeypatch):
    fake_work(tmp_path)
    for mod in (F, V, R, L, N, GN):
        monkeypatch.setattr(mod, "D", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    st = pd.read_parquet(tmp_path / "structs.parquet")
    pool = pd.DataFrame(
        {
            "key": [f"P{i}" for i in range(10)],
            "smiles": ["C" * (i + 3) for i in range(10)],
            "mass": 46.0 + np.arange(10) * 1e-5,
        }
    )
    (tmp_path / "pool").mkdir()
    np.savez(
        tmp_path / "pool/db_v2.npz",
        **V.build_db(st, np.load(tmp_path / "fp_morgan2.npy"), pool, nproc=1),
    )
    pool.to_parquet(tmp_path / "pool/db_v2_structs.parquet")
    (tmp_path / "oof").mkdir()
    json.dump(
        {"b": 0.0, "W": 2.0}, open(tmp_path / "oof/tims_window.json", "w")
    )
    L.main(["graphs", "--nproc", "1"])
    tier = tmp_path / "tier"
    tier.mkdir()
    fake_tier(
        tier,
        [
            "CCO",
            "COC",
            "CCCO",
            "CC(C)O",
            "c1ccccc1",
            "CCN",
            "CNC",
            "CC(=O)O",
            "OCC=O",
            "CCCCO",
        ],
    )
    N.main(["build", "--tier", str(tier), "--n", "8", "--nproc", "1"])
    z = np.load(tmp_path / "pc_negs.npz")
    assert (
        len(z["mass"]) == len(z["ptr"]) - 1
        and (np.diff(z["mass"]) >= 0).all()
        and len(z["mass"]) <= 8
    )
    qa = pd.read_parquet(tmp_path / "cv/queries_A.parquet")
    smi = dict(zip(st.ik14c, st.smiles))
    from rdkit import Chem

    evk = {
        Chem.MolToInchiKey(Chem.MolFromSmiles(smi[k]))[:14] for k in qa.ik14c
    }
    assert not (
        set(z["key"].astype(str)) & evk
    )  # the evaluation structures are never negatives
    L.main(
        [
            "train",
            "--tag",
            "fp0",
            "--d",
            "32",
            "--slayers",
            "1",
            "--mlayers",
            "1",
            "--heads",
            "4",
            "--k",
            "4",
            "--pc_k",
            "2",
            "--bs",
            "8",
            "--epochs",
            "1",
        ]
    )
    r = json.load(open(tmp_path / "fp/fp0/result.json"))
    assert np.isfinite(r["hist"][-1]["train"]) and r["args"]["pc_k"] == 2


def test_first_stage_trains_with_pubchem_negatives(tmp_path, monkeypatch):
    """11-18 H-FR-PC: pc_negs.py fp (the DB's packed width) and fprank.py train --pc_k"""
    test_build_and_train_with_pubchem_negatives(tmp_path, monkeypatch)
    N.main(
        [
            "fp",
            "--tier",
            str(tmp_path / "tier"),
            "--fp",
            "morgan",
            "--nproc",
            "1",
        ]
    )
    pf = np.load(tmp_path / "pc_negs_fp.npy")
    z = np.load(tmp_path / "pc_negs.npz")
    assert (
        pf.shape == (len(z["mass"]), V.load_db(str(tmp_path))["fp"].shape[1])
        and pf.dtype == np.uint8
        and pf.any()
    )
    R.main(
        [
            "train",
            "--tag",
            "frp0",
            "--d",
            "32",
            "--layers",
            "1",
            "--heads",
            "4",
            "--epochs",
            "1",
            "--bs",
            "8",
            "--k",
            "4",
            "--pc_k",
            "2",
        ]
    )
    r = json.load(open(tmp_path / "fp/frp0/args.json"))
    assert r["pc_k"] == 2
    assert (tmp_path / "fp/frp0/pred_A.npz").exists()


def test_flare_mines_pubchem_negatives_with_the_first_stage(
    tmp_path, monkeypatch
):
    """11-18 H-FLARE-PCM: --pc_mine TAG keeps the pc_k pool rows the first stage scores highest among --pc_pool drawn ones"""
    test_first_stage_trains_with_pubchem_negatives(tmp_path, monkeypatch)
    L.main(
        [
            "train",
            "--tag",
            "fpm0",
            "--d",
            "32",
            "--slayers",
            "1",
            "--mlayers",
            "1",
            "--heads",
            "4",
            "--k",
            "4",
            "--pc_k",
            "2",
            "--pc_mine",
            "frp0",
            "--pc_pool",
            "4",
            "--bs",
            "8",
            "--epochs",
            "1",
        ]
    )
    r = json.load(open(tmp_path / "fp/fpm0/result.json"))
    assert (
        np.isfinite(r["hist"][-1]["train"]) and r["args"]["pc_mine"] == "frp0"
    )


def test_first_stage_self_mines_pubchem_negatives(tmp_path, monkeypatch):
    """11-19 H-FR-PCM: fprank.py train --pc_k 2 --pc_pool 4 (the model's own hardest pool rows)"""
    test_first_stage_trains_with_pubchem_negatives(tmp_path, monkeypatch)
    R.main(
        [
            "train",
            "--tag",
            "frm1",
            "--d",
            "32",
            "--layers",
            "1",
            "--heads",
            "4",
            "--epochs",
            "1",
            "--bs",
            "8",
            "--k",
            "4",
            "--pc_k",
            "2",
            "--pc_pool",
            "4",
        ]
    )
    assert (
        json.load(open(tmp_path / "fp/frm1/args.json"))["pc_pool"] == 4
        and (tmp_path / "fp/frm1/pred_A.npz").exists()
    )
