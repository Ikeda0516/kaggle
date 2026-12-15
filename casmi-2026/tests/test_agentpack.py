"""11-27 H-AUTOLAB: exp/2026-11-27/agentpack.py puts labels only on the TRAIN sets and keeps the chain's final order."""

import importlib.util, os
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parent.parent


def load(tmp_path, monkeypatch):
    monkeypatch.setenv("CASMI_CHAIN", str(tmp_path / "chain"))
    monkeypatch.setenv("AGENTPACK_OUT", str(tmp_path / "out"))
    monkeypatch.setenv("AGENTPACK_SAMPLE", str(tmp_path / "sample"))
    monkeypatch.setenv("AGENTLAB_HOME", str(tmp_path / "home"))
    spec = importlib.util.spec_from_file_location(
        "agentpack", R / "exp/2026-11-27/agentpack.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fake(tmp_path, S, A):
    c = tmp_path / "chain"
    (c / f"ev/w505_{S}").mkdir(parents=True, exist_ok=True)
    o = pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m2"],
            smiles=["B", "A", "C"],
            metric_key=["KB", "KA", "KC"],
            neural_score=[1.0, 2.0, 3.0],
        )
    )
    o.to_parquet(c / f"ev/w505_{S}/neural_ours.parquet")
    o.assign(neural_score=[9.0, 8.0, 7.0]).to_parquet(
        c / f"ev/w505_{S}/neural_public.parquet"
    )
    pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles=["A;B", "C"])).to_csv(
        c / f"sub_505_{S}.csv", index=False
    )
    pd.DataFrame(
        dict(
            molecule_id=["m1", "m2"],
            ik14c=["KB", "KX"],
            set=["A1", "A2"],
            smiles=["B", "X"],
        )
    ).to_parquet(c / f"ans_{A}.parquet")


def test_train_set_gets_labels_eval_set_gets_none(tmp_path, monkeypatch):
    m = load(tmp_path, monkeypatch)
    fake(tmp_path, "cv2a", "cv2a")
    fake(tmp_path, "np3", "np3")
    t = m.candidates("cv2a")
    assert t.final_rank.tolist() == [1, 2, 1] and t.smiles.tolist() == [
        "A",
        "B",
        "C",
    ]
    assert t.label.tolist() == [0, 1, 0] and t.group.tolist() == [
        "A1",
        "A1",
        "A2",
    ]
    assert t.neural_score_public.tolist() == [8.0, 9.0, 7.0]
    e = m.candidates("np3")
    assert "label" not in e.columns and "group" not in e.columns
    assert not any(c in e.columns for c in ("ik14c", "set", "answer"))


def test_build_hides_real_ids_and_keeps_eval_sets_out_of_the_sample(
    tmp_path, monkeypatch
):
    m = load(tmp_path, monkeypatch)
    for S, A in (
        ("cv2a", "cv2a"),
        ("cv2b", "cv2b"),
        ("np3", "np3"),
        ("np2b2f", "np2b2"),
        ("nk2f", "nk2f"),
        ("b1n", "b1n"),
    ):
        fake(tmp_path, S, A)
    import shutil

    for S in ("cv2a", "cv2b"):
        shutil.copytree(
            tmp_path / f"chain/ev/w505_{S}", tmp_path / f"chain/ev/w505lf3_{S}"
        )
        shutil.copy(
            tmp_path / f"chain/sub_505_{S}.csv",
            tmp_path / f"chain/sub_505lf3_{S}.csv",
        )
    m.build()
    for S in ("cv2a", "np3"):
        t = pd.read_parquet(tmp_path / f"out/sets/{S}/candidates.parquet")
        assert t.molecule_id.str.fullmatch(
            r"q_[0-9a-f]{12}"
        ).all() and not set(t.molecule_id) & {"m1", "m2"}
    a = set(
        pd.read_parquet(
            tmp_path / "out/sets/cv2a/candidates.parquet"
        ).molecule_id
    )
    b = set(
        pd.read_parquet(
            tmp_path / "out/sets/cv2b/candidates.parquet"
        ).molecule_id
    )
    assert not a & b  # the same real id gets another opaque id per set
    mp = pd.read_parquet(tmp_path / "home/idmap.parquet")
    assert set(mp.columns) == {"set", "real_id", "opaque_id"} and len(mp) == 16
    assert (tmp_path / "home/.idkey").stat().st_mode & 0o077 == 0
    np3 = pd.read_parquet(tmp_path / "out/sets/np3/candidates.parquet")
    samp = set()
    for p in (tmp_path / "sample/sets").glob("*/candidates.parquet"):
        samp |= set(pd.read_parquet(p).molecule_id)
    assert (
        not samp & set(np3.molecule_id) and samp <= a | b
    )  # the sample holds train molecules only
