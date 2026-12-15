"""tools/gen_negs.py (11-18 H-FLARE-GN): same-formula edits of a structure (a substituent or a double bond moved) as hard negatives for FLARE."""

import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpmodel as F, cv2 as V, fprank as R, flare as L, gen_negs as N, metric as M
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from test_fpmodel import fake_work


def test_edits_keep_the_formula_and_change_the_structure():
    s = "COc1ccc(CCO)cc1"  # 4-methoxyphenethyl alcohol
    out = N.edits(s, nmax=8, seed=0)
    assert 0 < len(out) <= 8 and len(set(M.ik14(x) for x in out)) == len(out)
    f = CalcMolFormula(Chem.MolFromSmiles(s))
    assert all(
        CalcMolFormula(Chem.MolFromSmiles(x)) == f for x in out
    ) and M.ik14(s) not in {M.ik14(x) for x in out}
    assert N.edits("not a smiles", 8) == [] and N.edits("C", 8) == []
    assert N.edits(s, nmax=8, seed=0) == out  # deterministic


def test_merge_graphs_appends_rows_after_the_db():
    a = L.pack([L.graph_of(s) for s in ("CCO", "c1ccccc1")])
    b = L.pack([L.graph_of(s) for s in ("CC(C)O", "CCCN")])
    m = N.merge_graphs(a, b)
    assert (
        len(m["ptr"]) == 5
        and m["ptr"][-1] == len(m["x"])
        and m["eptr"][-1] == len(m["e"])
    )
    for i, s in enumerate(("CCO", "c1ccccc1", "CC(C)O", "CCCN")):
        x, e = L.graph_of(s)
        assert (m["x"][m["ptr"][i] : m["ptr"][i + 1]] == x).all() and (
            m["e"][m["eptr"][i] : m["eptr"][i + 1]] == e
        ).all()


def test_draw_takes_generated_rows_and_falls_back():
    off = np.array([0, 3, 3, 5])
    base = 100  # struct 0: 3 edits, struct 1: none, struct 2: 2
    fb = np.array([[7, 8], [9, 10], [11, 12]])
    d = N.draw(np.array([0, 1, 2]), off, base, 2, fb, np.random.default_rng(0))
    assert (
        d.shape == (3, 2)
        and set(d[0]) <= {100, 101, 102}
        and len(set(d[0])) == 2
    )
    assert d[1].tolist() == [9, 10] and sorted(d[2].tolist()) == [103, 104]
    d = N.draw(
        np.array([2]),
        np.array([0, 0, 0, 1]),
        base,
        2,
        np.array([[5, 6]]),
        np.random.default_rng(0),
    )
    assert d[0].tolist() == [100, 6]  # one edit, then the fallback


def test_build_and_train_end_to_end(tmp_path, monkeypatch):
    fake_work(tmp_path)
    for mod in (F, V, R, L, N):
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
    N.main(["build", "--nper", "4", "--nproc", "1"])
    z = np.load(tmp_path / "gen_negs.npz")
    assert (
        len(z["off"]) == len(st) + 1
        and z["off"][-1] == len(z["ptr"]) - 1
        and z["off"][-1] > 0
    )
    L.main(
        [
            "train",
            "--tag",
            "fg0",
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
            "--gen_k",
            "2",
            "--bs",
            "8",
            "--epochs",
            "1",
        ]
    )
    r = json.load(open(tmp_path / "fp/fg0/result.json"))
    assert np.isfinite(r["hist"][-1]["train"]) and r["args"]["gen_k"] == 2
