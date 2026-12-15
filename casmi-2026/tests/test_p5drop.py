"""11-28 (PLAN.md EXP-121): tools/p5drop.py removes from the chain's lists the candidates its post-processing added after scoring (not in
neural_ours.parquet: the P5 tail's generated candidates) and refills the list from the scored candidates in the drop0 order."""

import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import p5drop as P


def test_late_items_are_removed_and_the_list_refilled_from_the_scored_table():
    sub = pd.DataFrame(
        dict(molecule_id=["m1", "m2", "m3"], smiles=["a;X;b;Y;c", "p;q", "Z"])
    )
    ours = pd.DataFrame(
        dict(
            molecule_id=["m1"] * 5 + ["m2"] * 2,
            smiles=["a", "b", "c", "d", "e", "q", "p"],
        )
    )
    out = P.apply(sub, ours, k=4)
    assert out.molecule_id.tolist() == ["m1", "m2", "m3"]
    assert (
        out.smiles.tolist() == ["a;b;c;d", "p;q", "Z"]
    )  # m1: X, Y dropped, refilled with d (ours order); m3: nothing scored -> unchanged


def test_it_equals_the_drop0_order_of_contrast_apply():
    import contrast as CT

    rng = np.random.default_rng(0)
    smi = [f"s{i}" for i in range(40)]
    ours = pd.DataFrame(dict(molecule_id=["m"] * 30, smiles=smi[:30]))
    L = list(rng.permutation(smi[:30])[:20]) + ["L1", "L2", "L3"]
    L = list(rng.permutation(L))
    sub = pd.DataFrame(dict(molecule_id=["m"], smiles=[";".join(L)]))
    c = ours.copy()
    pos = {s: i + 1 for i, s in enumerate(L[:25])}
    c["final_rank"] = c.smiles.map(pos)
    c["cos"] = 0.0
    want = CT.order(c, 0.0).smiles.tolist()[:25]
    assert P.apply(sub, ours).smiles[0].split(";") == want


def test_the_gate_keeps_the_late_items_where_no_candidate_matches_a_library():
    sub = pd.DataFrame(
        dict(molecule_id=["m1", "m2"], smiles=["a;X;b", "p;Y;q"])
    )
    ours = pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m1", "m2", "m2"],
            smiles=["a", "b", "c", "p", "q"],
            library_max=[0.9, 0.1, np.nan, 0.2, np.nan],
        )
    )
    out = P.apply_gated(sub, ours, tau=0.5)
    assert (
        out.smiles.tolist() == ["a;b;c", "p;Y;q"]
    )  # m1 has a library match (0.9): drop X; m2 has none (0.2): keep the chain's list


def test_keep_holds_the_chosen_late_items_and_drops_the_others():
    sub = pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles=["a;P;v;b", "q"]))
    ours = pd.DataFrame(
        dict(molecule_id=["m1", "m1", "m1", "m2"], smiles=["a", "b", "c", "q"])
    )
    out = P.apply_keep(sub, ours, {"m1": {"v"}}, k=4)
    assert (
        out.smiles.tolist() == ["a;v;b;c", "q"]
    )  # P (a P5 insert) dropped, v (a VT insert) kept in order, refilled with c


def test_vt_inserts_are_the_late_items_absent_before_the_vt_step():
    final = pd.DataFrame(dict(molecule_id=["m1"], smiles=["a;V;P;b"]))
    before = pd.DataFrame(dict(molecule_id=["m1"], smiles=["a;P;b;c"]))
    ours = pd.DataFrame(dict(molecule_id=["m1"] * 3, smiles=["a", "b", "c"]))
    assert P.vt_inserts(final, before, ours) == {"m1": {"V"}}
