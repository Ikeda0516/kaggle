"""11-28 H-CONTRAST-SUB: tools/contrast.py (peak cloud <-> atom graph contrastive re-ranking of the chain's list)."""

import json, sys
from pathlib import Path

import numpy as np, pandas as pd, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import contrast as C


def test_mol_tensors_features_and_limits():
    f, A = C.mol_tensors("CCO")
    assert f.shape == (C.NA, 32) and A.shape == (C.NA, C.NA)
    assert (
        f[0, 0] == 1 and f[2, 2] == 1 and f[3:].sum() == 0
    )  # C, C, O one-hot; padding is zero
    assert A[0, 1] and A[1, 0] and A[1, 2] and not A[0, 2]
    assert (
        C.mol_tensors("not a smiles") is None
        and C.mol_tensors("C" * 70) is None
    )


def test_cloud_keeps_the_strongest_peaks_and_encodes_the_adduct():
    mz = np.arange(1, 101, dtype=float) * 3.0
    it = np.arange(1, 101, dtype=float)
    p, m, g = C.cloud(mz, it, 400.0, "[M+H]+")
    assert m.sum() == C.NPK and p.shape == (C.NPK, 5)
    assert np.isclose(p[:, 0].max(), 0.3) and np.isclose(
        p[:, 1].max(), 0.0, atol=1e-5
    )  # strongest peak normalised to 1 -> log10 ~ 0
    assert (
        g[C.ADDS.index("[M+H]+")] == 1
        and np.isclose(g[-2], 0.4)
        and g[-1] == 0
    )
    p, m, g = C.cloud([100.0, np.nan], [1.0, 2.0], np.nan, "[M-H]-")
    assert (
        m.sum() == 1 and g[-1] == 1 and np.isclose(g[-2], 0.1)
    )  # no precursor -> the largest m/z


def test_rerank_order_matches_the_rule():
    c = pd.DataFrame(
        dict(
            molecule_id=["a"] * 4,
            smiles=["s1", "s2", "s3", "s4"],
            final_rank=[1, 2, 3, np.nan],
            cos=[0.1, 0.9, 0.2, 0.95],
        )
    )
    o0 = C.order(c, 0.0)
    assert o0.smiles.tolist() == ["s1", "s2", "s3", "s4"]
    z = (c.cos - c.cos.mean()) / c.cos.std()
    sc = -np.log(c.final_rank.fillna(40.0)) + 2.0 * z
    assert (
        C.order(c, 2.0).smiles.tolist()
        == c.smiles[np.argsort(-sc.values, kind="stable")].tolist()
    )
    c1 = c.copy()
    c1["cos"] = np.nan
    assert C.order(c1, 5.0).smiles.tolist() == [
        "s1",
        "s2",
        "s3",
        "s4",
    ]  # unscored -> z 0


def test_merge_keep_holds_the_chain_positions_of_unscored_items():
    chain = ["x1", "n1", "x2", "n2", "x3"]  # n* are not in the scored table
    assert C.merge_keep(
        chain, ["x3", "x1", "x2"], scored={"x1", "x2", "x3"}
    ) == ["x3", "n1", "x1", "n2", "x2"]
    assert C.merge_keep(
        chain, ["x2", "y9", "x1", "x3"], scored={"x1", "x2", "x3", "y9"}
    ) == ["x2", "n1", "y9", "n2", "x1", "x3"]  # beyond-25 items can enter
    assert C.merge_keep(
        ["a", "b"], ["b", "a", "c"], scored={"a", "b", "c"}, k=3
    ) == ["b", "a", "c"]  # a list shorter than k is extended


def toy(n=24, seed=0):
    rng = np.random.default_rng(seed)
    smi = ["CCO", "CCN", "CCCC", "c1ccccc1", "CC(=O)O", "CCOC", "NCCO", "OCCO"]
    rows = []
    for i in range(n):
        s = smi[i % len(smi)]
        k = int(rng.integers(4, 12))
        rows.append(
            dict(
                ingest_lib="libx" if i % 5 else "enveda-np-examples",
                inchikey14=f"K{i % len(smi):013d}",
                normalized_smiles=s,
                ms2_mzs=np.sort(rng.uniform(30, 200, k)).tolist(),
                ms2_normalized_intensities=rng.uniform(0.01, 1, k).tolist(),
                precursor_mz=float(rng.uniform(50, 300)),
                adduct="[M+H]+",
            )
        )
    return pd.DataFrame(rows)


def test_train_save_load_and_apply_end_to_end(tmp_path):
    t = toy()
    t.to_parquet(tmp_path / "train.parquet", row_group_size=8)
    C.train(
        str(tmp_path / "train.parquet"),
        str(tmp_path / "m"),
        epochs=1,
        batch=8,
        device="cpu",
    )
    cfg = json.loads((tmp_path / "m/config.json").read_text())
    assert cfg["epochs"] == 1 and cfg["exclude_libs"] == ["enveda-np-examples"]
    model = C.load(str(tmp_path / "m"), device="cpu")
    sub = pd.DataFrame(
        dict(molecule_id=["m1", "m2"], smiles=["CCO;CCN;NEWONE;CCCC", "OCCO"])
    )
    ours = pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m1", "m1"],
            smiles=["CCO", "CCN", "CCCC", "c1ccccc1"],
        )
    )
    q = toy(3, seed=1).assign(molecule_id="m1")
    out = C.apply(sub, ours, q, model, lam=0.25, device="cpu", mode="keep")
    assert (
        out.molecule_id.tolist() == ["m1", "m2"] and out.smiles[1] == "OCCO"
    )  # a molecule without scored rows is untouched
    L = out.smiles[0].split(";")
    assert (
        L[2] == "NEWONE"
        and set(L) == {"CCO", "CCN", "NEWONE", "CCCC", "c1ccccc1"}
        and len(L) == 5
    )
    d = (
        C.apply(sub, ours, q, model, lam=0.25, device="cpu", mode="drop")
        .smiles[0]
        .split(";")
    )
    assert "NEWONE" not in d and set(d) == {"CCO", "CCN", "CCCC", "c1ccccc1"}
    z = (
        C.apply(sub, ours, q, model, lam=0.0, device="cpu", mode="keep")
        .smiles[0]
        .split(";")
    )
    assert z[:4] == [
        "CCO",
        "CCN",
        "NEWONE",
        "CCCC",
    ]  # lambda 0 keeps the chain order


def test_an_ensemble_averages_the_cosines(tmp_path):
    t = toy()
    t.to_parquet(tmp_path / "train.parquet", row_group_size=8)
    C.train(
        str(tmp_path / "train.parquet"),
        str(tmp_path / "m0"),
        epochs=1,
        batch=8,
        device="cpu",
        seed=0,
    )
    C.train(
        str(tmp_path / "train.parquet"),
        str(tmp_path / "m1"),
        epochs=1,
        batch=8,
        device="cpu",
        seed=1,
    )
    assert json.loads((tmp_path / "m1/config.json").read_text())["seed"] == 1
    m0, m1 = C.load(str(tmp_path / "m0")), C.load(str(tmp_path / "m1"))
    q = toy(3, seed=1).assign(molecule_id="m1")
    smi = ["CCO", "CCN", "CCCC"]
    a0, c0 = C.embed(m0, q, smi)
    a1, c1 = C.embed(m1, q, smi)
    want = {
        s: (float(a0["m1"] @ c0[s]) + float(a1["m1"] @ c1[s])) / 2 for s in smi
    }
    got = C.cosines(
        [m0, m1], q, pd.DataFrame(dict(molecule_id=["m1"] * 3, smiles=smi))
    )
    assert np.allclose(got, [want[s] for s in smi], atol=1e-6)
    assert np.allclose(
        C.cosines(
            m0, q, pd.DataFrame(dict(molecule_id=["m1"] * 3, smiles=smi))
        ),
        [float(a0["m1"] @ c0[s]) for s in smi],
        atol=1e-6,
    )
    sub = pd.DataFrame(dict(molecule_id=["m1"], smiles=["CCO;CCN;CCCC"]))
    ours = pd.DataFrame(dict(molecule_id=["m1"] * 3, smiles=smi))
    assert (
        C.apply(sub, ours, q, [m0, m0], lam=5.0).smiles.tolist()
        == C.apply(sub, ours, q, m0, lam=5.0).smiles.tolist()
    )


def test_load_all_reads_every_model_file(tmp_path):
    import shutil

    t = toy()
    t.to_parquet(tmp_path / "train.parquet", row_group_size=8)
    C.train(
        str(tmp_path / "train.parquet"),
        str(tmp_path / "m"),
        epochs=1,
        batch=8,
        device="cpu",
    )
    shutil.copy(tmp_path / "m/model.pt", tmp_path / "m/model_s1.pt")
    ms = C.load_all(str(tmp_path / "m"))
    assert len(ms) == 2
    with pytest.raises(AssertionError):
        C.load_all(str(tmp_path))


def test_isomer_batches_group_the_same_formula():
    f = np.array(["C2H6O", "C3H8", "C2H6O", "C6H6", "C3H8", "C2H6O"])
    rng = np.random.default_rng(0)
    order = C.iso_order(np.arange(6), f, rng)
    assert sorted(order.tolist()) == list(range(6))
    runs = [f[i] for i in order]
    changes = sum(a != b for a, b in zip(runs, runs[1:]))
    assert changes == 2  # 3 formula blocks, contiguous
