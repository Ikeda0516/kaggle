"""tools/mknb.py (11-16): our submission notebook = a public notebook, unchanged, plus one appended post-processing cell."""

import ast, json, sys
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "tools"))
import mknb as M


def fake(tmp):
    nb = dict(
        cells=[
            dict(cell_type="markdown", metadata={}, source=["# t"]),
            dict(
                cell_type="code",
                metadata={},
                source=["x = 1\n"],
                outputs=[],
                execution_count=None,
            ),
        ],
        metadata={"kaggle": {"accelerator": "nvidiaTeslaT4"}},
        nbformat=4,
        nbformat_minor=4,
    )
    d = tmp / "base"
    d.mkdir()
    (d / "b.ipynb").write_text(json.dumps(nb))
    meta = dict(
        id="someone/their-nb",
        id_no=1,
        title="their nb",
        code_file="b.ipynb",
        language="python",
        kernel_type="notebook",
        is_private=False,
        enable_gpu=True,
        enable_internet=False,
        dataset_sources=["a/b", "c/d"],
        kernel_sources=["e/f"],
        competition_sources=["comp"],
        model_sources=[],
        docker_image="img@sha256:1",
        machine_shape="NvidiaTeslaT4",
    )
    (d / "kernel-metadata.json").write_text(json.dumps(meta))
    return d


def test_build_appends_one_cell_and_keeps_everything_else(tmp_path):
    d = fake(tmp_path)
    out = tmp_path / "out"
    M.build(
        d / "b.ipynb",
        d / "kernel-metadata.json",
        out,
        slug="casmi-own-w1",
        title="casmi own w1",
        user="me",
        post="window",
        params=dict(b=0.57, W=2.69),
    )
    nb = json.loads((out / "casmi-own-w1.ipynb").read_text())
    base = json.loads((d / "b.ipynb").read_text())
    assert (
        nb["cells"][:-1] == base["cells"]
        and nb["metadata"] == base["metadata"]
        and len(nb["cells"]) == 3
    )
    src = "".join(nb["cells"][-1]["source"])
    ast.parse(src)  # the appended cell is valid Python
    assert (
        "def window_first" in src
        and "0.57" in src
        and "2.69" in src
        and "submission_before_post.csv" in src
        and "except Exception" in src
    )
    m = json.loads((out / "kernel-metadata.json").read_text())
    assert (
        m["id"] == "me/casmi-own-w1"
        and m["is_private"] is True
        and m["enable_internet"] is False
        and m["enable_gpu"] is True
        and "id_no" not in m
    )
    assert (
        m["dataset_sources"] == ["a/b", "c/d"]
        and m["kernel_sources"] == ["e/f"]
        and m["competition_sources"] == ["comp"]
        and m["code_file"] == "casmi-own-w1.ipynb"
    )
    assert m["docker_image"] == "img@sha256:1"


def test_the_appended_cell_runs_and_never_breaks_a_submission(
    tmp_path, monkeypatch
):
    import pandas as pd

    src = (
        M.post_cell("window", dict(b=0.0, W=5.0))
        .replace("/kaggle/working", str(tmp_path))
        .replace("/kaggle/input", str(tmp_path / "input"))
    )
    comp = (
        tmp_path / "input/competitions/enveda-CASMI26-molecule-id-mass-spectra"
    )
    comp.mkdir(parents=True)
    pd.DataFrame(
        {
            "molecule_id": ["m1", "m2"],
            "adduct": ["[M+H]+", "[M+H]+"],
            "precursor_mz": [47.049136, 61.028406],
            "spectrum_id": ["s1", "s2"],
        }
    ).to_parquet(comp / "test.parquet")
    pd.DataFrame(
        {"molecule_id": ["m1", "m2"], "smiles": ["CC(=O)O;CCO", "CCO;CC(=O)O"]}
    ).to_csv(tmp_path / "submission.csv", index=False)
    exec(compile(src, "cell", "exec"), {})
    out = pd.read_csv(tmp_path / "submission.csv")
    assert (
        out.smiles.tolist() == ["CCO;CC(=O)O", "CC(=O)O;CCO"]
        and (tmp_path / "submission_before_post.csv").exists()
    )
    # a broken input leaves the submission as it was
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nm1,CCO\n")
    (comp / "test.parquet").write_bytes(b"not parquet")
    exec(compile(src, "cell", "exec"), {})
    assert (
        tmp_path / "submission.csv"
    ).read_text() == "molecule_id,smiles\nm1,CCO\n"


def test_unknown_post_is_refused(tmp_path):
    with pytest.raises(KeyError):
        M.post_cell("nosuch", {})


def test_none_post_is_a_control(tmp_path):
    d = fake(tmp_path)
    out = tmp_path / "out"
    M.build(
        d / "b.ipynb",
        d / "kernel-metadata.json",
        out,
        slug="casmi-own-ctl",
        title="t",
        user="me",
        post="none",
        params={},
    )
    nb = json.loads((out / "casmi-own-ctl.ipynb").read_text())
    src = "".join(nb["cells"][-1]["source"])
    ast.parse(src)
    assert "submission" not in src and json.loads(
        (out / "kernel-metadata.json").read_text()
    )["dataset_sources"] == ["a/b", "c/d"]


def test_stack_post_runs_on_a_working_dir_and_never_breaks_a_submission(
    tmp_path,
):
    """11-25 H-STACK-SUB: the cell inlines metric.ik14, stackfeat and stackapply and the weights JSON; it reorders rank 1's formula block"""
    import pandas as pd

    W = dict(
        feats=["ice"],
        mu=[0.0],
        sd=[1.0],
        mode="formula",
        nets=[dict(w1=[[1.0]], b1=[10.0], w2=[[1.0]], b2=[0.0])],
    )
    (tmp_path / "input/w").mkdir(parents=True)
    (tmp_path / "input/w/stack505_w.json").write_text(json.dumps(W))
    src = (
        M.post_cell("stack", {})
        .replace("/kaggle/working", str(tmp_path))
        .replace("/kaggle/input", str(tmp_path / "input"))
    )
    ast.parse(src)
    assert (
        "def ik14" in src
        and "def frame" in src
        and "def apply" in src
        and len(src) < 60000
    )
    pd.DataFrame(
        dict(
            molecule_id=["m1"] * 2,
            metric_key=["LFQSCWFLJHTTHZ", "LCGLNKUTAGEVQW"],
            ice=[1.0, 5.0],
        )
    ).to_parquet(tmp_path / "neural_ours.parquet")
    pd.DataFrame(
        dict(
            molecule_id=["m1"] * 2,
            metric_key=["LFQSCWFLJHTTHZ", "LCGLNKUTAGEVQW"],
            neural_cos=0.0,
            neural_fp=0.0,
            neural_score=0.0,
            neural_std=0.0,
        )
    ).to_parquet(tmp_path / "neural_public.parquet")
    (tmp_path / "variants").mkdir()
    pd.DataFrame(
        {"molecule_id": ["m1", "m2"], "smiles": ["CCO;COC", "CCC"]}
    ).to_csv(tmp_path / "submission.csv", index=False)
    exec(compile(src, "cell", "exec"), {})
    out = pd.read_csv(tmp_path / "submission.csv")
    assert (
        out.smiles.tolist() == ["COC;CCO", "CCC"]
        and (tmp_path / "submission_before_post.csv").exists()
    )
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nm1,CCO\n")
    (tmp_path / "neural_ours.parquet").write_bytes(b"bad")
    exec(compile(src, "cell", "exec"), {})
    assert (
        tmp_path / "submission.csv"
    ).read_text() == "molecule_id,smiles\nm1,CCO\n"


def test_stack_post_refuses_when_the_chain_files_lack_a_feature(tmp_path):
    import pandas as pd

    W = dict(
        feats=["ice", "var_V0"],
        mu=[0.0, 0.0],
        sd=[1.0, 1.0],
        mode="formula",
        nets=[dict(w1=[[1.0, 0.0]], b1=[10.0], w2=[[1.0]], b2=[0.0])],
    )
    (tmp_path / "input/w").mkdir(parents=True)
    (tmp_path / "input/w/stack505_w.json").write_text(json.dumps(W))
    src = (
        M.post_cell("stack", {})
        .replace("/kaggle/working", str(tmp_path))
        .replace("/kaggle/input", str(tmp_path / "input"))
    )
    pd.DataFrame(
        dict(
            molecule_id=["m1"] * 2,
            metric_key=["LFQSCWFLJHTTHZ", "LCGLNKUTAGEVQW"],
            ice=[1.0, 5.0],
        )
    ).to_parquet(tmp_path / "neural_ours.parquet")
    pd.DataFrame(
        dict(
            molecule_id=["m1"] * 2,
            metric_key=["LFQSCWFLJHTTHZ", "LCGLNKUTAGEVQW"],
            neural_cos=0.0,
            neural_fp=0.0,
            neural_score=0.0,
            neural_std=0.0,
        )
    ).to_parquet(tmp_path / "neural_public.parquet")
    (tmp_path / "submission.csv").write_text(
        "molecule_id,smiles\nm1,CCO;COC\n"
    )  # no variants/ directory
    exec(compile(src, "cell", "exec"), {})
    assert (
        tmp_path / "submission.csv"
    ).read_text() == "molecule_id,smiles\nm1,CCO;COC\n"


def _stack_inputs(tmp_path, train_keys):
    import pandas as pd

    W = dict(
        feats=["ice"],
        mu=[0.0],
        sd=[1.0],
        mode="formula",
        nets=[dict(w1=[[1.0]], b1=[10.0], w2=[[1.0]], b2=[0.0])],
    )
    (tmp_path / "input/w").mkdir(parents=True)
    (tmp_path / "input/w/stack505_w.json").write_text(json.dumps(W))
    if train_keys is not None:
        (tmp_path / "input/comp").mkdir(parents=True)
        pd.DataFrame(
            dict(ingest_lib="gnps", inchikey14=train_keys)
        ).to_parquet(tmp_path / "input/comp/train.parquet")
    keys = ["LFQSCWFLJHTTHZ", "LCGLNKUTAGEVQW"]  # ethanol, dimethyl ether
    for m in ("m1", "m2"):
        pass
    pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m2", "m2"],
            metric_key=keys * 2,
            ice=[1.0, 5.0, 1.0, 5.0],
        )
    ).to_parquet(tmp_path / "neural_ours.parquet")
    pd.DataFrame(
        dict(
            molecule_id=["m1", "m1", "m2", "m2"],
            metric_key=keys * 2,
            neural_cos=0.0,
            neural_fp=0.0,
            neural_score=0.0,
            neural_std=0.0,
        )
    ).to_parquet(tmp_path / "neural_public.parquet")
    (tmp_path / "variants").mkdir()
    pd.DataFrame(
        {"molecule_id": ["m1", "m2"], "smiles": ["CCO;COC", "COC;CCO"]}
    ).to_csv(tmp_path / "submission.csv", index=False)
    return (
        M.post_cell("stacknovel", {})
        .replace("/kaggle/working", str(tmp_path))
        .replace("/kaggle/input", str(tmp_path / "input"))
    )


def test_stacknovel_keeps_molecules_whose_rank1_is_a_train_structure(tmp_path):
    """11-27 H-STACK-NOVEL: m1's rank 1 (ethanol) is in train -> unchanged; m2's rank 1 (dimethyl ether) is not -> re-ordered by ice"""
    import pandas as pd

    src = _stack_inputs(tmp_path, ["LFQSCWFLJHTTHZ"])
    ast.parse(src)
    exec(compile(src, "cell", "exec"), {})
    assert pd.read_csv(tmp_path / "submission.csv").smiles.tolist() == [
        "CCO;COC",
        "COC;CCO",
    ]


def test_stacknovel_reorders_when_no_rank1_is_in_train(tmp_path):
    import pandas as pd

    src = _stack_inputs(tmp_path, ["AAAAAAAAAAAAAA"])
    exec(compile(src, "cell", "exec"), {})
    assert pd.read_csv(tmp_path / "submission.csv").smiles.tolist() == [
        "COC;CCO",
        "COC;CCO",
    ]


def test_stacknovel_without_train_leaves_the_submission(tmp_path):
    src = _stack_inputs(tmp_path, None)
    before = (tmp_path / "submission.csv").read_text()
    exec(compile(src, "cell", "exec"), {})
    assert (tmp_path / "submission.csv").read_text() == before


def test_stacknovel_ext_loads_the_same_code_from_the_inputs(tmp_path):
    """11-27: the loader cell runs stacknovel_cell.py (= post_cell("stacknovel")) found among the inputs; without it nothing changes"""
    import pandas as pd

    src = _stack_inputs(
        tmp_path, ["LFQSCWFLJHTTHZ"]
    )  # the full cell with this test's paths
    loader = M.post_cell("stacknovel_ext", {}).replace(
        "/kaggle/input", str(tmp_path / "input")
    )
    ast.parse(loader)
    assert len(loader) < 1000
    before = (tmp_path / "submission.csv").read_text()
    exec(compile(loader, "cell", "exec"), {})
    assert (
        tmp_path / "submission.csv"
    ).read_text() == before  # no stacknovel_cell.py yet
    (tmp_path / "input/w/stacknovel_cell.py").write_text(src)
    exec(compile(loader, "cell", "exec"), {})
    assert pd.read_csv(tmp_path / "submission.csv").smiles.tolist() == [
        "CCO;COC",
        "COC;CCO",
    ]
    assert json.loads(json.dumps(M.EXTRA_DATA))["stacknovel_ext"] == [
        "ikeda0516/casmi-stack505-w"
    ]


def test_contrast_ext_applies_the_dataset_model_and_never_breaks_a_submission(
    tmp_path,
):
    """11-28 H-CONTRAST-SUB: the cell finds casmi_contrast.json among the inputs, imports contrast.py from that directory, applies its
    model.pt (keep mode) to the chain's submission.csv with neural_ours.parquet and the competition test.parquet; any error leaves the file"""
    import pandas as pd, shutil

    sys.path.insert(0, str(R / "tests"))
    import test_contrast as TC, contrast as CT

    d = tmp_path / "input/casmi-contrast-v1"
    d.mkdir(parents=True)
    TC.toy(40).to_parquet(tmp_path / "tr.parquet", row_group_size=20)
    CT.train(
        str(tmp_path / "tr.parquet"), str(d), epochs=1, batch=8, device="cpu"
    )
    shutil.copy(R / "tools/contrast.py", d / "contrast.py")
    shutil.copy(d / "config.json", d / "casmi_contrast.json")
    c = tmp_path / "input/enveda-casmi26-molecule-id-mass-spectra"
    c.mkdir(parents=True)
    TC.toy(3, seed=1).assign(molecule_id="m1").to_parquet(c / "test.parquet")
    pd.DataFrame(
        dict(molecule_id=["m1"] * 3, smiles=["CCO", "CCN", "CCCC"])
    ).to_parquet(tmp_path / "neural_ours.parquet")
    pd.DataFrame(
        {"molecule_id": ["m1", "m2"], "smiles": ["CCO;CCN;NEW;CCCC", "OCCO"]}
    ).to_csv(tmp_path / "submission.csv", index=False)
    src = (
        M.post_cell("contrast_ext", {})
        .replace("/kaggle/working", str(tmp_path))
        .replace("/kaggle/input", str(tmp_path / "input"))
    )
    ast.parse(src)
    exec(compile(src, "cell", "exec"), {})
    out = pd.read_csv(tmp_path / "submission.csv")
    L = out.smiles[0].split(";")
    assert (
        out.molecule_id.tolist() == ["m1", "m2"]
        and out.smiles[1] == "OCCO"
        and L[2] == "NEW"
        and sorted(L) == sorted(["CCO", "CCN", "NEW", "CCCC"])
    )
    assert (tmp_path / "submission_before_post.csv").exists()
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nm1,CCO\n")
    (tmp_path / "neural_ours.parquet").write_bytes(b"bad")
    exec(compile(src, "cell", "exec"), {})
    assert (
        tmp_path / "submission.csv"
    ).read_text() == "molecule_id,smiles\nm1,CCO\n"
    assert M.EXTRA_DATA["contrast_ext"] == ["ikeda0516/casmi-contrast-v1"]


def test_build_appends_several_posts_in_order(tmp_path):
    """11-28 H-COMBO: --post stack,contrast_ext appends the stack cell then the contrast cell; the extra datasets of both are attached once"""
    d = fake(tmp_path)
    out = tmp_path / "out"
    M.build(
        d / "b.ipynb",
        d / "kernel-metadata.json",
        out,
        slug="casmi-own-combo",
        title="t",
        user="me",
        post="stack,contrast_ext",
        params={},
    )
    nb = json.loads((out / "casmi-own-combo.ipynb").read_text())
    assert len(nb["cells"]) == 4
    a, b = ("".join(c["source"]) for c in nb["cells"][-2:])
    ast.parse(a)
    ast.parse(b)
    assert "H-STACK" in a and "H-CONTRAST-SUB" in b
    m = json.loads((out / "kernel-metadata.json").read_text())
    assert m["dataset_sources"] == [
        "a/b",
        "c/d",
        "ikeda0516/casmi-stack505-w",
        "ikeda0516/casmi-contrast-v1",
    ]


def test_contrast_drop_ext_is_the_same_cell_in_drop_mode():
    a, b = (
        M.post_cell("contrast_ext", {}),
        M.post_cell("contrast_drop_ext", {}),
    )
    ast.parse(b)
    assert (
        "mode='keep'" in a
        and "mode='drop'" in b
        and "mode='keep'" not in b
        and M.EXTRA_DATA["contrast_drop_ext"]
        == ["ikeda0516/casmi-contrast-v1"]
    )


def test_contrast_iso_posts_use_the_iso_dataset():
    assert M.post_cell("contrast_iso_ext", {}) == M.post_cell(
        "contrast_ext", {}
    ) and M.post_cell("contrast_iso_drop_ext", {}) == M.post_cell(
        "contrast_drop_ext", {}
    )
    assert (
        M.EXTRA_DATA["contrast_iso_ext"]
        == M.EXTRA_DATA["contrast_iso_drop_ext"]
        == ["ikeda0516/casmi-contrast-iso"]
    )


def test_p5drop_cell_runs_on_a_working_dir_and_never_breaks_a_submission(
    tmp_path,
):
    import pandas as pd

    src = M.post_cell("p5drop", {}).replace("/kaggle/working", str(tmp_path))
    ast.parse(src)
    assert "def apply" in src
    pd.DataFrame(
        dict(molecule_id=["m1"] * 3, smiles=["a", "b", "c"])
    ).to_parquet(tmp_path / "neural_ours.parquet")
    pd.DataFrame(
        {"molecule_id": ["m1", "m2"], "smiles": ["a;X;b", "q"]}
    ).to_csv(tmp_path / "submission.csv", index=False)
    exec(compile(src, "cell", "exec"), {})
    assert (
        pd.read_csv(tmp_path / "submission.csv").smiles.tolist()
        == ["a;b;c", "q"]
        and (tmp_path / "submission_before_post.csv").exists()
    )
    # 12-05: the result is also in a small file (the output listing of a
    # big notebook can be refused with 429, the log then cannot be read)
    st = (tmp_path / "own_post_status.txt").read_text()
    assert st.startswith("applied") and "1 of 2 lists changed" in st
    (tmp_path / "submission.csv").write_text("molecule_id,smiles\nm1,a\n")
    (tmp_path / "neural_ours.parquet").write_bytes(b"bad")
    exec(compile(src, "cell", "exec"), {})
    assert (
        tmp_path / "submission.csv"
    ).read_text() == "molecule_id,smiles\nm1,a\n"
    assert (tmp_path / "own_post_status.txt").read_text().startswith("skipped")


def test_source_body_starts_at_the_first_statement_after_the_docstring():
    """11-29 H-TOOLING: mknb cuts by the syntax tree, whatever a formatter does to the imports"""
    for head in (
        '"""Doc import math."""\n',
        "#!/usr/bin/env python3\n'''Doc\nimport math\n'''\n# note\n",
        "",
    ):
        assert (
            M.source_body(head + "import glob\nimport math\n\n\nX = 1\n")
            == "import glob\nimport math\n\n\nX = 1\n"
        )


def test_every_inlined_cell_compiles_after_any_layout_change():
    for post in (
        "window",
        "npblock",
        "nplast",
        "p5drop",
        "stack",
        "stacknovel",
    ):
        src = M.post_cell(post, dict(b=0.5, W=2.0))
        ast.parse(src)
        assert "import numpy as np" in src and not src.lstrip().startswith(
            ('"', "'")
        )


def test_ranklab_cell_applies_frozen_models_or_leaves_the_file(tmp_path):
    """11-29 H-RANKLAB: the cell finds the dataset by casmi_ranklab.json"""
    import shutil

    import pandas as pd

    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from casmi.lab import net, space

    work, inp = tmp_path / "working", tmp_path / "input"
    comp = inp / "enveda-CASMI26-molecule-id-mass-spectra"
    ds = inp / "ranklab"
    for d in (work, comp, ds / "models/f00000", ds / "pkg/casmi/lab"):
        d.mkdir(parents=True)
    pd.DataFrame(
        dict(
            molecule_id=["a"],
            ms2_mzs=[[50.0, 60.0]],
            ms2_normalized_intensities=[[1.0, 0.5]],
            precursor_mz=[100.0],
            adduct=["[M+H]+"],
        )
    ).to_parquet(comp / "test.parquet")
    sub = pd.DataFrame(dict(molecule_id=["a"], smiles=["CCO;OCCO;CCN"]))
    sub.to_csv(work / "submission.csv", index=False)
    pd.DataFrame(
        dict(
            molecule_id=["a"] * 2,
            smiles=["CCO", "CCN"],
            baseline_rank=[1, 2],
        )
    ).to_parquet(work / "neural_ours.parquet")
    src = M.post_cell("ranklab_ext", {})
    src = src.replace("/kaggle/working", str(work))
    src = src.replace("/kaggle/input", str(inp))
    ast.parse(src)
    before = (work / "submission.csv").read_text()
    exec(compile(src, "cell", "exec"), {})
    assert (work / "submission.csv").read_text() == before
    for f in ("__init__", "chem", "net", "apply"):
        shutil.copy(root / f"src/casmi/lab/{f}.py", ds / "pkg/casmi/lab")
    (ds / "pkg/casmi/__init__.py").write_text("")
    c = dict(space.config(0), d=16, heads=4, cross=0, spec_layers=1)
    state = {k: v.half() for k, v in net.Ranker(c).state_dict().items()}
    torch.save(state, ds / "models/f00000/model.pt")
    text = json.dumps(dict(model={k: v for k, v in c.items()}))
    (ds / "models/f00000/config.json").write_text(text)
    cfg = dict(lam=0.0, drop=True)
    (ds / "casmi_ranklab.json").write_text(json.dumps(cfg))
    exec(compile(src, "cell", "exec"), {})
    got = pd.read_csv(work / "submission.csv").smiles[0]
    assert got == "CCO;CCN"
    assert (work / "submission_before_post.csv").read_text() == before


def test_dual_post_runs_b_and_fuses_or_leaves_a(tmp_path):
    """12-06 H-P5FUSE: --post p5drop,dual appends the P5 cell then the dual cell (tools/dualfuse.py inline, k and w as given); the B
    notebook comes from the private dataset ikeda0516/casmi-dual-b; without it the cell leaves A's list"""
    d = fake(tmp_path)
    out = tmp_path / "out"
    M.build(d / "b.ipynb", d / "kernel-metadata.json", out, slug="casmi-own-dual",
            title="t", user="me", post="p5drop,dual", params={"k": 1, "w": 0.4})
    nb = json.loads((out / "casmi-own-dual.ipynb").read_text())
    p5, dual = ("".join(c["source"]) for c in nb["cells"][-2:])
    ast.parse(dual)
    assert "def apply" in p5 and "def dual" in dual and "def fuse_sub" in dual
    assert "dual('/kaggle/working', _bnb[0], 1, 0.4)" in dual
    m = json.loads((out / "kernel-metadata.json").read_text())
    assert m["dataset_sources"][-1] == "ikeda0516/casmi-dual-b"
    w = tmp_path / "working"
    w.mkdir()
    (w / "submission.csv").write_text("molecule_id,smiles\nm1,a\n")
    src = dual.replace("/kaggle/working", str(w)).replace("/kaggle/input", str(tmp_path / "noinput"))
    exec(compile(src, "cell", "exec"), {})
    assert (w / "submission.csv").read_text() == "molecule_id,smiles\nm1,a\n"


def test_pubex_cell_moves_example_structures_last(tmp_path):
    """12-08 H-PUBEX: the rendered cell, run against a fake input tree, demotes the examples' structures."""
    import pandas as pd
    from rdkit import Chem

    import mknb

    smi = ["CCO", "CCN", "CCC", "c1ccccc1", "CC(=O)O"]
    k14 = {s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in smi}
    comp = tmp_path / "input" / "competitions" / "enveda-casmi26-molecule-id-mass-spectra"
    comp.mkdir(parents=True)
    ex = [f"EXKEY{i:09d}" for i in range(249)] + [k14["CCO"]]
    rows = pd.DataFrame({"ingest_lib": ["enveda-np-examples"] * 250 + ["gnps"] * 2,
                         "inchikey14": ex + [k14["CCN"], k14["CCC"]]})
    rows.to_parquet(comp / "train.parquet", index=False)
    work = tmp_path / "working"
    work.mkdir()
    pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO;CCN;CCC", "c1ccccc1;CC(=O)O"]}).to_csv(work / "submission.csv", index=False)
    cell = mknb.post_cell("pubex", {}).replace("/kaggle/input", str(tmp_path / "input")).replace("/kaggle/working", str(work))
    exec(compile(cell, "pubex_cell", "exec"), {})
    out = pd.read_csv(work / "submission.csv")
    assert list(out.smiles) == ["CCN;CCC;CCO", "c1ccccc1;CC(=O)O"]
    assert (work / "submission_before_post.csv").exists()
    assert (work / "own_post_status.txt").read_text().startswith("applied: 1 of 2 lists changed; 1 new rank 1; 250 example structures")


def test_pubex_cell_leaves_the_file_without_train(tmp_path):
    import pandas as pd

    import mknb

    work = tmp_path / "working"
    work.mkdir()
    pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCO;CCN"]}).to_csv(work / "submission.csv", index=False)
    cell = mknb.post_cell("pubex", {}).replace("/kaggle/input", str(tmp_path / "input")).replace("/kaggle/working", str(work))
    exec(compile(cell, "pubex_cell", "exec"), {})
    assert list(pd.read_csv(work / "submission.csv").smiles) == ["CCO;CCN"]
    assert (work / "own_post_status.txt").read_text().startswith("skipped:")


def test_extd_cell_runs_source_d_and_attaches_the_dataset(tmp_path):
    """12-08 H-EXTLIB: the rendered cell applies tools/extd.py; the kernel gets ikeda0516/casmi-extlib-d."""
    import json

    import pandas as pd

    import mknb
    import test_extd as T

    inp, work = T._tree(tmp_path)
    cell = mknb.post_cell("extd", {}).replace("/kaggle/input", str(inp)).replace("/kaggle/working", str(work))
    exec(compile(cell, "extd_cell", "exec"), {})
    out = pd.read_csv(work / "submission.csv").set_index("molecule_id").smiles
    assert out["m1"] == f"{T.CAF};CCO;CCN" and out["m2"] == "CCC;CCCC"
    assert (work / "own_post_status.txt").read_text().startswith("applied: ")
    base = tmp_path / "base"
    base.mkdir()
    (base / "nb.ipynb").write_text(json.dumps(dict(cells=[], metadata={}, nbformat=4, nbformat_minor=5)))
    (base / "kernel-metadata.json").write_text(json.dumps(dict(id="x/y", dataset_sources=["a/b"])))
    mknb.main(["--base", str(base), "--slug", "s", "--post", "extd", "--out", str(tmp_path / "o")])
    m = json.loads((tmp_path / "o" / "kernel-metadata.json").read_text())
    assert m["dataset_sources"] == ["a/b", "ikeda0516/casmi-extlib-d"]


def test_extd_cell_without_source_d_leaves_the_file(tmp_path):
    import pandas as pd

    import mknb
    import test_extd as T

    inp, work = T._tree(tmp_path, with_d=False)
    before = (work / "submission.csv").read_text()
    cell = mknb.post_cell("extd", {}).replace("/kaggle/input", str(inp)).replace("/kaggle/working", str(work))
    exec(compile(cell, "extd_cell", "exec"), {})
    assert (work / "submission.csv").read_text() == before
    assert (work / "own_post_status.txt").read_text().startswith("skipped:")


def test_isdb_cell_reranks_and_attaches_the_dataset(tmp_path):
    """12-09 H-ISDB: the rendered cell applies tools/isdb_post.py; the kernel gets the public ISDB dataset."""
    import json

    import pandas as pd

    import mknb
    import test_isdb_post as T

    lists = {"m1": ["CO", "CCCO", "CCO"], "m2": ["CCO", "CO"]}
    rows = [T.row("CO", [10.0, 20.0], [1.0, 1.0]), T.row("CCO", [50.0, 60.0, 70.0], [1.0, 0.5, 0.25])]
    work, inp, _ = T.make(tmp_path, lists, rows)
    cell = mknb.post_cell("isdb", {}).replace("/kaggle/input", str(inp)).replace("/kaggle/working", str(work))
    exec(compile(cell, "isdb_cell", "exec"), {})
    out = pd.read_csv(work / "submission.csv").set_index("molecule_id").smiles
    assert out["m1"] == "CCO;CCCO;CO" and out["m2"] == "CCO;CO"
    assert (work / "own_post_status.txt").read_text().splitlines()[-1].startswith("isdb applied: ")
    base = tmp_path / "base"
    base.mkdir()
    (base / "nb.ipynb").write_text(json.dumps(dict(cells=[], metadata={}, nbformat=4, nbformat_minor=5)))
    (base / "kernel-metadata.json").write_text(json.dumps(dict(id="x/y", dataset_sources=["a/b"])))
    mknb.main(["--base", str(base), "--slug", "s", "--post", "isdb", "--out", str(tmp_path / "o")])
    m = json.loads((tmp_path / "o" / "kernel-metadata.json").read_text())
    assert m["dataset_sources"] == ["a/b", "hemantkumarbk/isdb-np-insilico-msms-library"]


def test_isdb_cell_without_the_library_leaves_the_file(tmp_path):
    import pandas as pd

    import mknb
    import test_isdb_post as T

    lists = {"m1": ["CO", "CCCO", "CCO"]}
    work, inp, _ = T.make(tmp_path, lists, [], write_isdb=False)
    cell = mknb.post_cell("isdb", {}).replace("/kaggle/input", str(inp)).replace("/kaggle/working", str(work))
    exec(compile(cell, "isdb_cell", "exec"), {})
    assert list(pd.read_csv(work / "submission.csv").smiles) == ["CO;CCCO;CCO"]
    assert (work / "own_post_status.txt").read_text().splitlines()[-1].startswith("isdb skipped: ")


def test_pcfwd_ext_cell_reranks_from_the_dataset_and_attaches_it(tmp_path):
    """12-09 H-PCLOUD: the rendered cell imports pc_post from the dataset folder (found by pc_choice.json) and re-ranks; a missing
    dataset leaves submission.csv as it was; the kernel gets ikeda0516/casmi-pcfwd."""
    import json
    import shutil

    import pandas as pd
    import torch

    import mknb
    import pcfwd as P
    import test_pc_post as T

    work, inp = tmp_path / "working", tmp_path / "input"
    comp, ddir = inp / "enveda-casmi26-molecule-id-mass-spectra", inp / "casmi-pcfwd"
    for d in (work, comp):
        d.mkdir(parents=True)
    T._test_frame().to_parquet(comp / "test.parquet")
    sub = pd.DataFrame(dict(molecule_id=["m1", "m2"], smiles=["CCO;COC;CC(=O)O;OCC=O", "CC(=O)O"]))
    sub.to_csv(work / "submission.csv", index=False)
    cell = mknb.post_cell("pcfwd_ext", {}).replace("/kaggle/input", str(inp)).replace("/kaggle/working", str(work))
    exec(compile(cell, "pcfwd_cell", "exec"), {})  # no dataset yet
    assert (work / "own_post_pcfwd.txt").read_text().startswith("skipped:")
    assert pd.read_csv(work / "submission.csv").smiles.tolist() == sub.smiles.tolist()
    ddir.mkdir()
    for f in ("pcfwd.py", "pc_post.py"):
        shutil.copy(Path(__file__).resolve().parents[1] / "tools" / f, ddir / f)
    torch.manual_seed(0)
    m = P.build_model(d=32, layers=1, groups=4, arm="full", hidden=64)
    torch.save(dict(cfg=m.cfg, state=m.state_dict()), ddir / "model.pt")
    (ddir / "pc_choice.json").write_text(json.dumps(dict(tag="t", arm="full", w=8.0)))
    exec(compile(cell, "pcfwd_cell", "exec"), {})
    assert (work / "own_post_pcfwd.txt").read_text().startswith("applied: ")
    assert (work / "own_post_status.txt").read_text().splitlines()[-1].startswith("pcfwd applied: ")
    out = pd.read_csv(work / "submission.csv")
    assert sorted(out.smiles[0].split(";")) == sorted(sub.smiles[0].split(";")) and out.smiles[1] == "CC(=O)O"
    base = tmp_path / "base"
    base.mkdir()
    (base / "nb.ipynb").write_text(json.dumps(dict(cells=[], metadata={}, nbformat=4, nbformat_minor=5)))
    (base / "kernel-metadata.json").write_text(json.dumps(dict(id="x/y", dataset_sources=["a/b"])))
    mknb.main(["--base", str(base), "--slug", "s", "--post", "isdb,pcfwd_ext", "--out", str(tmp_path / "o")])
    meta = json.loads((tmp_path / "o" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["a/b", "hemantkumarbk/isdb-np-insilico-msms-library", "ikeda0516/casmi-pcfwd"]


def _redirect(cell, inp, work):
    """The cell with /kaggle/input and /kaggle/working pointed at the test's folders, inside the packed source too (20:01)."""
    import base64
    import lzma
    import re

    m = re.search(r"b85decode\((['\"])([^'\"]+)\1\)", cell)
    if m:
        src = lzma.decompress(base64.b85decode(m.group(2))).decode("utf-8")
        src = src.replace("/kaggle/input", str(inp)).replace("/kaggle/working", str(work))
        cell = cell[:m.start(2)] + base64.b85encode(lzma.compress(src.encode("utf-8"))).decode("ascii") + cell[m.end(2):]
    return cell.replace("/kaggle/input", str(inp)).replace("/kaggle/working", str(work))


def _netprop_tree(tmp_path):
    """A /kaggle/input with the competition, MassBank, GNPS and extlib; a /kaggle/working with submission.csv."""
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(R / "tests"))
    import test_netprop_cell as T

    inp, work = tmp_path / "input", tmp_path / "working"
    comp = inp / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    comp.mkdir(parents=True)
    work.mkdir()
    sub, test, libs = T.write_inputs(comp)
    sub.replace(work / "submission.csv")
    mb = inp / "datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized"
    mb.mkdir(parents=True)
    pd.DataFrame(dict(inchikey=["YYYYYYYYYYYYYY-X-N"], ion_mode=["positive"], mzs=[[50.0]], intensities=[[1.0]])).to_parquet(
        mb / "spectra.parquet")
    for d in ("datasets/taeyangg4/casmi26-extlib-gnps-full",):
        p = inp / d
        p.mkdir(parents=True)
        pd.DataFrame(dict(inchikey14=["ZZZZZZZZZZZZZZ"], ionization_mode=["positive"])).to_parquet(p / "ext_meta.parquet")
        np.save(p / "ext_mz.npy", np.array([[50.0, 0.0]]))
        np.save(p / "ext_in.npy", np.array([[1.0, 0.0]]))
    return inp, work, T


def test_netprop_cell_reranks_in_its_own_namespace(tmp_path):
    """12-11 H-NET3: the rendered cell runs tools/netprop_cell.py in a namespace of its own and rewrites submission.csv."""
    import pandas as pd

    inp, work, T = _netprop_tree(tmp_path)
    cell = _redirect(M.post_cell("netprop", {}), inp, work)
    ns = {}
    exec(compile(cell, "netprop_cell", "exec"), ns)
    out = pd.read_csv(work / "submission.csv").set_index("molecule_id").smiles
    assert out["m0"].split(";")[0] == T.CRESOL_O
    assert "moved" in (work / "own_post_netprop.txt").read_text()
    assert not {"run", "prep", "rerank", "consensus"} & set(ns)  # nothing leaks into the notebook's globals


def test_netprop_cell_without_a_library_leaves_the_file(tmp_path):
    import shutil

    inp, work, T = _netprop_tree(tmp_path)
    shutil.rmtree(inp / "datasets/taeyangg4")
    before = (work / "submission.csv").read_text()
    cell = _redirect(M.post_cell("netprop", {}), inp, work)
    exec(compile(cell, "netprop_cell", "exec"), {})
    assert (work / "submission.csv").read_text() == before
    assert "missing" in (work / "own_post_netprop.txt").read_text()


def test_netprop_post_goes_before_extd_and_attaches_nothing(tmp_path):
    """15:14: netprop runs before extd (extd's Source D first guesses stay) and adds no dataset (an extra ext_meta.parquet
    would change which library the chain's Stage 7 and extd load)."""
    base = fake(tmp_path)
    M.main(["--base", str(base), "--slug", "s", "--post", "netprop,extd,pubex", "--out", str(tmp_path / "o")])
    nb = json.loads((tmp_path / "o" / "s.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"][-3:]]
    assert "H-NET3" in cells[0] and "H-EXTLIB" in cells[1] and "H-PUBEX" in cells[2]
    assert "H-NET3" not in cells[1] + cells[2]
    m = json.loads((tmp_path / "o" / "kernel-metadata.json").read_text())
    assert m["dataset_sources"] == ["a/b", "c/d", "ikeda0516/casmi-extlib-d"]
    assert "netprop" not in M.EXTRA_DATA
    ast.parse("".join(nb["cells"][-3]["source"]))


def test_netprop_cell_skips_late_in_the_session(tmp_path):
    """15:24: past 8.8 h of the notebook's session (NB_T0, the chain's own clock) the cell leaves submission.csv alone."""
    import time

    inp, work, T = _netprop_tree(tmp_path)
    before = (work / "submission.csv").read_text()
    cell = _redirect(M.post_cell("netprop", {}), inp, work)
    exec(compile(cell, "netprop_cell", "exec"), {"NB_T0": time.time() - 8.9 * 3600})
    assert (work / "submission.csv").read_text() == before
    exec(compile(cell, "netprop_cell", "exec"), {"NB_T0": time.time() - 1.0 * 3600})
    assert (work / "submission.csv").read_text() != before


def test_netprop_cell_ships_the_tool_source_packed_byte_for_byte():
    """20:01: the source is lzma + b85 packed (the kernel must stay under 1 MiB); unpacked it is tools/netprop_cell.py as is."""
    import base64
    import lzma
    import re

    cell = M.post_cell("netprop", {})
    ast.parse(cell)
    lit = re.search(r"b85decode\((['\"])([^'\"]+)\1\)", cell).group(2)
    got = lzma.decompress(base64.b85decode(lit)).decode("utf-8")
    assert got == (Path(M.__file__).parent / "netprop_cell.py").read_text()
    assert len(cell) < 9000


def _netlib_tree(tmp_path):
    """the netprop tree with the columns the analog search reads, and one analog of m0 in train"""
    import numpy as np
    import pandas as pd

    inp, work, T = _netprop_tree(tmp_path)
    train = next(inp.rglob("train.parquet"))
    t = pd.read_parquet(train).assign(normalized_smiles=T.CRESOL_P, precursor_mz=180.0)
    t.to_parquet(train)
    mb = next(inp.rglob("spectra.parquet"))
    m = pd.read_parquet(mb).assign(smiles="CCO", precursor_mz=47.0)
    m.to_parquet(mb)
    g = next(inp.rglob("ext_meta.parquet"))
    pd.read_parquet(g).assign(normalized_smiles="CCO", precursor_mz=47.0).to_parquet(g)
    assert np.load(g.parent / "ext_mz.npy").shape == (1, 2)
    return inp, work, T


def test_netlib_cell_runs_packed_and_leaks_nothing(tmp_path):
    import pandas as pd

    inp, work, T = _netlib_tree(tmp_path)
    cell = _redirect(M.post_cell("netlib", {}), inp, work)
    ast.parse(cell)
    ns = {}
    exec(compile(cell, "netlib_cell", "exec"), ns)
    info = (work / "own_post_netlib.txt").read_text()
    assert "'analogs': 'on'" in info and "with_analogs" in info, info
    assert pd.read_csv(work / "submission.csv").set_index("molecule_id").smiles["m0"].split(";")[0] == T.CRESOL_O
    assert not {"run", "C", "analogs", "pack"} & set(ns)
    assert not (work / "submission.csv.netlib.tmp").exists()


def test_netlib_cell_late_does_plain_netprop_then_nothing(tmp_path):
    import time

    inp, work, T = _netlib_tree(tmp_path)
    before = (work / "submission.csv").read_text()
    cell = _redirect(M.post_cell("netlib", {}), inp, work)
    exec(compile(cell, "netlib_cell", "exec"), {"NB_T0": time.time() - 8.9 * 3600})
    assert (work / "submission.csv").read_text() == before
    exec(compile(cell, "netlib_cell", "exec"), {"NB_T0": time.time() - 8.5 * 3600})
    assert "'analogs': 'off'" in (work / "own_post_netlib.txt").read_text()
    assert (work / "submission.csv").read_text() != before


def test_netlib_cell_ships_both_sources():
    import base64
    import lzma
    import re

    cell = M.post_cell("netlib", {})
    lit = re.search(r"b85decode\((['\"])([^'\"]+)\1\)", cell).group(2)
    got = json.loads(lzma.decompress(base64.b85decode(lit)))
    here = Path(M.__file__).parent
    assert got == [(here / "netprop_cell.py").read_text(), (here / "netlib_cell.py").read_text()]
    assert len(cell) < 13500
