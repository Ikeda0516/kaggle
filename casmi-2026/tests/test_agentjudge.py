"""11-27 H-AUTOLAB: tools/agentjudge.py reads only strict TSVs behind a matching MANIFEST, scores rerank lists against the hidden answers and
CV weights against the known Public directions, and writes numbers only where the research run can read."""

import hashlib, importlib.util, json, os, time
from pathlib import Path
import numpy as np, pandas as pd
import pytest

R = Path(__file__).resolve().parents[1]
KA, KB, KC, KD = (
    "AAAAAAAAAAAAAA",
    "BBBBBBBBBBBBBB",
    "CCCCCCCCCCCCCC",
    "DDDDDDDDDDDDDD",
)


@pytest.fixture
def J(tmp_path, monkeypatch):
    for k, d in (
        ("AGENTLAB_ROOT", "root"),
        ("CASMI_CHAIN", "chain"),
        ("AGENTPACK_OUT", "pack"),
        ("AGENTLAB_HOME", "home"),
    ):
        (tmp_path / d).mkdir()
        monkeypatch.setenv(k, str(tmp_path / d))
    root, chain, pack, home = (
        tmp_path / d for d in ("root", "chain", "pack", "home")
    )
    (root / "oof").mkdir()
    (root / "logs").mkdir()
    (root / "research").mkdir()
    (pack / "sets/np3").mkdir(parents=True)
    json.dump(
        dict(train_sets=[], eval_sets=["np3"]), open(pack / "sets.json", "w")
    )
    pd.DataFrame(
        dict(
            molecule_id=["q_1", "q_1", "q_2", "q_2"],
            smiles=["A", "B", "C", "D"],
            metric_key=[KA, KB, KC, KD],
            final_rank=[1.0, 2.0, 1.0, 2.0],
        )
    ).to_parquet(pack / "sets/np3/candidates.parquet")
    pd.DataFrame(
        dict(molecule_id=["m1", "m2"], ik14c=[KB, KC], set=["N2", "N2"])
    ).to_parquet(chain / "ans_np3.parquet")
    pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles=["A;B", "C;D"])).to_csv(
        chain / "sub_505_np3.csv", index=False
    )
    pd.DataFrame(
        dict(
            set=["np3"] * 3,
            real_id=["m1", "m2", "m3"],
            opaque_id=["q_1", "q_2", "q_3"],
        )
    ).to_parquet(home / "idmap.parquet")
    spec = importlib.util.spec_from_file_location(
        "agentjudge", R / "tools/agentjudge.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, root, home, pack


def out(home, pack, name, files, manifest=True):
    d = home / "out" / name
    d.mkdir(parents=True)
    for f, txt in files.items():
        (d / f).write_text(txt)
    if manifest:
        m = "".join(
            f"{hashlib.sha256((d / f).read_bytes()).hexdigest()}  {f}\n"
            for f in files
        )
        m += f"{hashlib.sha256((pack / 'sets.json').read_bytes()).hexdigest()}  PACK_SETS_JSON\n"
        (d / "MANIFEST").write_text(m)
    (d / "rc").write_text("0 0\n")
    return d


def test_rerank_is_scored_and_summarised_with_numbers_only(J):
    m, root, home, pack = J
    out(
        home,
        pack,
        "a112719_good",
        {
            "rerank_keys.tsv": f"q_1\tnp3\t{KB};{KA}\nm1\tnp3\t{KA}\nq_9\tnp3\t{KA}\nbad line ; rm -rf\n",
            "notes.tsv": "auc\t0.9\nx y\tz\ne\t+\n",
        },
    )
    m.main([])
    r = json.loads((home / "judged/a112719_good.json").read_text())
    s = r["rerank"]["sets"]["np3"]
    assert (s["chain"], s["exp"], s["covered"], s["up"], s["dn"]) == (
        0.75,
        1.0,
        1,
        1,
        0,
    ) and r["pack_matches"]
    assert r["notes"] == {"auc": 0.9}
    summ = (root / "research/agentlab_summary.tsv").read_text()
    assert (
        "a112719_good" in summ and "0.25" not in summ
    )  # 1 molecule changed: no numbers
    assert (
        "details kept keyed-side" in (root / "logs/ALERT").read_text()
        and "+0.2500" in (root / "oof/agentlab.tsv").read_text()
    )
    assert (
        "a112719_good" in (root / "oof/agentlab.tsv").read_text()
        and "agentlab judged" in (root / "logs/ALERT").read_text()
    )
    m.main([])
    assert (root / "oof/agentlab.tsv").read_text().count(
        "a112719_good"
    ) == 1  # judged once


def test_waits_for_a_matching_manifest(J):
    m, root, home, pack = J
    d = out(
        home, pack, "a112719_wait", {"rerank_keys.tsv": f"q_2\tnp3\t-;{KC}\n"}
    )
    (d / "rerank_keys.tsv").write_text(
        f"q_2\tnp3\t{KC}\n"
    )  # changed after the manifest
    m.main([])
    assert not (home / "judged/a112719_wait.json").exists()
    out(
        home,
        pack,
        "a112719_nomani",
        {"rerank_keys.tsv": f"q_2\tnp3\t{KC}\n"},
        manifest=False,
    )
    m.main([])
    assert not (home / "judged/a112719_nomani.json").exists()


def test_a_stale_start_marker_becomes_an_error_verdict(J):
    m, root, home, pack = J
    out(home, pack, "a112719_hung", {"rerank_keys.tsv": f"q_2\tnp3\t{KC}\n"})
    (home / "judged").mkdir(exist_ok=True)
    st = home / "judged/a112719_hung.started"
    st.write_text("x")
    old = time.time() - 9000
    os.utime(st, (old, old))
    m.main([])
    assert json.loads((home / "judged/a112719_hung.json").read_text())[
        "error"
    ].startswith("the judgement crashed")


def test_weights_closer_to_public_than_uniform(J):
    m, root, home, pack = J
    t = pd.DataFrame(
        dict(
            molecule_id=["m1", "m2"],
            set=["N2", "N2"],
            rr_chain=[1.0, 0.5],
            rr_npblock=[0.95, 0.65],
            rr_nplast=[0.95, 0.65],
            rr_stack=[0.95, 0.65],
            rr_stacknovel=[0.95, 0.65],
        )
    )  # deltas -0.05 / +0.15: uniform +0.05
    t.to_parquet(root / "oof/v3check_505_np3.parquet")
    d = out(
        home,
        pack,
        "a112719_w",
        {"cvweights.tsv": "q_1\tnp3\t1\nq_2\tnp3\t0\n"},
    )
    r = m.judge_weights(
        (d / "cvweights.tsv").read_bytes(), np.random.default_rng(0)
    )
    assert (
        r["changes"]["npblock"]["weighted"] == -0.05
        and r["changes"]["npblock"]["uniform"] == 0.05
        and r["closer"] == 4
        and r["negative"] == 4
        and r["verdict"].startswith("candidate")
    )
    d2 = out(
        home,
        pack,
        "a112719_w2",
        {"cvweights.tsv": "q_1\tnp3\t0\nq_2\tnp3\t1\n"},
    )
    assert m.judge_weights(
        (d2 / "cvweights.tsv").read_bytes(), np.random.default_rng(0)
    )["verdict"].startswith("no")


def test_shrinking_toward_zero_alone_does_not_pass(J):
    m, root, home, pack = J
    t = pd.DataFrame(
        dict(
            molecule_id=["m1", "m2", "m3"],
            set=["N2", "N2", "C3"],
            rr_chain=[1.0, 0.5, 0.0],
            rr_npblock=[1.0, 0.7, 0.0],
            rr_nplast=[0.5, 0.3, 0.0],
            rr_stack=[1.0, 0.7, 0.0],
            rr_stacknovel=[1.0, 0.7, 0.0],
        )
    )
    t.to_parquet(root / "oof/v3check_505_np3.parquet")
    d = out(
        home,
        pack,
        "a112719_shrink",
        {"cvweights.tsv": "q_1\tnp3\t1\nq_2\tnp3\t1\nq_3\tnp3\t50\n"},
    )
    r = m.judge_weights(
        (d / "cvweights.tsv").read_bytes(), np.random.default_rng(0)
    )
    assert (
        r["closer"] == 4
        and r["negative"] == 1
        and r["verdict"].startswith("no")
        and r["weight_on_unmoved"] > 0.9
    )


def test_coarse_numbers_are_published_only_when_enough_molecules_changed(
    J, tmp_path
):
    m, root, home, pack = J
    n = 60
    ids = [f"m{i}" for i in range(n)]
    pd.DataFrame(
        dict(molecule_id=ids, ik14c=[KB] * n, set=["N2"] * n)
    ).to_parquet(tmp_path / "chain/ans_np3.parquet")
    pd.DataFrame(dict(molecule_id=ids, smiles=["A;B"] * n)).to_csv(
        tmp_path / "chain/sub_505_np3.csv", index=False
    )
    pd.DataFrame(
        dict(
            set=["np3"] * n,
            real_id=ids,
            opaque_id=[f"q_{i}" for i in range(n)],
        )
    ).to_parquet(home / "idmap.parquet")
    out(
        home,
        pack,
        "a112719_many",
        {
            "rerank_keys.tsv": "".join(
                f"q_{i}\tnp3\t{KB};{KA}\n" for i in range(n)
            )
        },
    )
    m.main([])
    summ = (
        (root / "research/agentlab_summary.tsv")
        .read_text()
        .splitlines()[-1]
        .split("\t")
    )
    assert summ[4] == "+0.50" and summ[5] == "np3:+0.50"


def test_rerank_is_also_judged_against_the_chain_without_its_late_candidates(
    J,
):
    """11-28 (EXP-118): the pack holds only the chain's SCORED candidates, so any experiment list drops the candidates the chain added
    after scoring; 'drop0' = the chain's list without them (pack order) isolates the model's own effect, and a candidate needs it too"""
    m, root, home, pack = J
    pd.DataFrame(
        dict(molecule_id=["m1", "m2"], smiles=["A;X;B", "C;D"])
    ).to_csv(root.parent / "chain/sub_505_np3.csv", index=False)
    out(
        home,
        pack,
        "a112801_drop",
        {"rerank_keys.tsv": f"q_1\tnp3\t{KA};{KB}\nq_2\tnp3\t{KC};{KD}\n"},
    )
    m.main([])
    s = json.loads((home / "judged/a112801_drop.json").read_text())["rerank"][
        "sets"
    ]["np3"]
    assert (s["chain"], s["drop0"], s["exp"]) == (
        round((1 / 3 + 1) / 2, 4),
        0.75,
        0.75,
    ) and s["d_vs_drop0"] == 0.0
    r = json.loads((home / "judged/a112801_drop.json").read_text())["rerank"]
    assert r["verdict"].startswith("no")


def test_rerank_keep_mode_holds_the_late_candidates_in_place(J):
    """11-28 H-CONTRAST-SUB: 'keep' merges the experiment's order of the scored candidates into the chain's list, the late candidates
    (not in the pack) staying at their positions -- the form a submission uses"""
    m, root, home, pack = J
    pd.DataFrame(
        dict(molecule_id=["m1", "m2"], smiles=["A;X;B", "C;D"])
    ).to_csv(root.parent / "chain/sub_505_np3.csv", index=False)
    out(
        home,
        pack,
        "a112802_keep",
        {"rerank_keys.tsv": f"q_1\tnp3\t{KB};{KA}\nq_2\tnp3\t{KD};{KC}\n"},
    )
    m.main([])
    s = json.loads((home / "judged/a112802_keep.json").read_text())["rerank"][
        "sets"
    ]["np3"]
    assert (s["exp"], s["keep"]) == (0.75, 0.75) and s["d_keep"] == round(
        0.75 - (1 / 3 + 1) / 2, 4
    )  # m1: B;X;A -> 1, m2: D;C -> 1/2
