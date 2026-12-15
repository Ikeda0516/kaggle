"""tools/npblock.py (11-21 H-NPBLOCK, EXP-071): within the first 5 positions, candidates with rank 1's formula: natural-product keys first."""

import ast, json, sys
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "tools"))
import npblock as N, mknb as M
from rdkit import Chem


def k14(s):
    m = Chem.MolFromSmiles(s)
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(m)[:14]


def test_reorder_block_only_same_formula_first5():
    # rank 1 = propan-1-ol (C3H8O), rank 2 = ethyl methyl ether (C3H8O), rank 3 = acetic acid (other formula), rank 4 = propan-2-ol (C3H8O)
    L = ["CCCO", "CCOC", "CC(=O)O", "CC(C)O", "CCCCO", "CCC(C)O"]
    np_keys = {k14("CC(C)O"), k14("CCOC")}
    out = N.reorder(L, np_keys)
    assert (
        out[:4] == ["CCOC", "CC(C)O", "CC(=O)O", "CCCO"] and out[4:] == L[4:]
    )  # other formula keeps its slot; positions >= 5 untouched
    assert (
        N.reorder(L, set()) == L
        and N.reorder(["CCCO"], np_keys) == ["CCCO"]
        and N.reorder([], np_keys) == []
    )


def test_reorder_keeps_order_inside_groups_and_bad_smiles():
    L = ["CCCO", "not_a_smiles", "CCOC", "CC(C)O"]
    np_keys = {k14("CC(C)O")}
    assert N.reorder(L, np_keys) == ["CC(C)O", "not_a_smiles", "CCCO", "CCOC"]


def test_apply_frame():
    sub = pd.DataFrame(
        {"molecule_id": ["m1", "m2"], "smiles": ["CCCO;CCOC", "CCO"]}
    )
    out = N.apply(sub, {k14("CCOC")})
    assert out.smiles.tolist() == [
        "CCOC;CCCO",
        "CCO",
    ] and out.molecule_id.tolist() == ["m1", "m2"]


def test_mknb_npblock_cell(tmp_path):
    src = M.post_cell("npblock", {})
    ast.parse(src)
    assert (
        "def reorder" in src
        and "casmi-np-keys" in src
        and "except Exception" in src
        and "submission_before_post.csv" in src
    )
    src = src.replace("/kaggle/working", str(tmp_path)).replace(
        "/kaggle/input", str(tmp_path / "input")
    )
    d = tmp_path / "input/datasets/ikeda0516/casmi-np-keys"
    d.mkdir(parents=True)
    pd.DataFrame({"k": [k14("CCOC")]}).to_parquet(d / "np_keys.parquet")
    pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCCO;CCOC"]}).to_csv(
        tmp_path / "submission.csv", index=False
    )
    exec(compile(src, "cell", "exec"), {})
    assert (
        pd.read_csv(tmp_path / "submission.csv").smiles.tolist()
        == ["CCOC;CCCO"]
        and (tmp_path / "submission_before_post.csv").exists()
    )
    (d / "np_keys.parquet").unlink()
    pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCCO;CCOC"]}).to_csv(
        tmp_path / "submission.csv", index=False
    )
    exec(
        compile(src, "cell", "exec"), {}
    )  # missing dataset: the submission is left as it was
    assert pd.read_csv(tmp_path / "submission.csv").smiles.tolist() == [
        "CCCO;CCOC"
    ]


def test_mknb_npblock_adds_dataset(tmp_path):
    from test_mknb import fake

    d = fake(tmp_path)
    out = tmp_path / "out"
    M.build(
        d / "b.ipynb",
        d / "kernel-metadata.json",
        out,
        slug="casmi-own-npb",
        title="t",
        user="me",
        post="npblock",
        params={},
    )
    m = json.loads((out / "kernel-metadata.json").read_text())
    assert m["dataset_sources"] == ["a/b", "c/d", "ikeda0516/casmi-np-keys"]


def test_np_last_reverses_the_groups():
    L = ["CCCO", "CCOC", "CC(=O)O", "CC(C)O"]
    np_keys = {k14("CCCO")}
    assert N.reorder(L, np_keys, np_first=False) == [
        "CCOC",
        "CC(C)O",
        "CC(=O)O",
        "CCCO",
    ]


def test_mknb_nplast_cell():
    src = M.post_cell("nplast", {})
    ast.parse(src)
    assert (
        "np_first=False" in src
        and "casmi-np-keys" in src
        and "except Exception" in src
    )
