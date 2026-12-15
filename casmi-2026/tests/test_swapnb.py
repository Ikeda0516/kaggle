"""tools/swapnb.py (11-18)."""

import base64, hashlib, json, sys
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "tools"))
import swapnb as S

LINE = S.ORIG


def make(frozen_cells):
    fz = json.dumps(
        {"cells": [{"cell_type": "code", "source": s} for s in frozen_cells]}
    ).encode()
    src = f"x = 1\nFROZEN_SHA256 = '{hashlib.sha256(fz).hexdigest()}'\nFROZEN_B64 = '{base64.b64encode(fz).decode()}'\nprint(len(FROZEN_B64))\n"
    return {
        "cells": [
            {"cell_type": "markdown", "source": "t"},
            {"cell_type": "code", "source": src},
            {"cell_type": "code", "source": "y = 2"},
        ]
    }


def test_only_the_fpnet_line_and_the_pin_change():
    nb = make(["import glob\n" + LINE + "\nbank = f(_FULL)\n", "other"])
    before = json.loads(json.dumps(nb))
    out, sha = S.patch_notebook(nb, "casmi26-fpnet-ftnobce")
    src = out["cells"][1]["source"]
    fz = base64.b64decode(src.split("FROZEN_B64 = '")[1].split("'")[0])
    assert (
        hashlib.sha256(fz).hexdigest() == sha
        and f"FROZEN_SHA256 = '{sha}'" in src
    )
    code = json.loads(fz)["cells"][0]["source"]
    assert (
        "casmi26-fpnet-ftnobce/**/fpnet_full1.pt', recursive=True) or glob.glob('/kaggle/input/**/casmi26-fpnet-full1/**/fpnet_full1.pt'"
        in code
    )
    assert (
        code.splitlines()[0] == "import glob"
        and code.splitlines()[2] == "bank = f(_FULL)"
        and len(code.splitlines()) == 3
    )
    assert (
        out["cells"][0] == before["cells"][0]
        and out["cells"][2] == before["cells"][2]
    )
    compile(code, "frozen", "exec")


def test_refuses_a_changed_base():
    with pytest.raises(AssertionError, match="occurs 0 times"):
        S.patch_notebook(make(["no such line"]), "casmi26-fpnet-ftnobce")
    nb = make([LINE])
    src = nb["cells"][1]["source"]
    pin = src.split("FROZEN_SHA256 = '")[1][:64]
    nb["cells"][1]["source"] = src.replace(pin, "0" * 64)
    with pytest.raises(AssertionError, match="pin does not match"):
        S.patch_notebook(nb, "casmi26-fpnet-ftnobce")
    with pytest.raises(AssertionError, match="bad dirname"):
        S.patch_frozen(LINE, "../x")


def test_metadata_is_private_ours_and_adds_the_dataset():
    m = S.metadata(
        {
            "id": "a/b",
            "id_no": 1,
            "dataset_sources": ["x/y"],
            "enable_gpu": True,
            "enable_internet": False,
            "is_private": False,
        },
        "casmi-own-swap",
        "ikeda0516",
        "ikeda0516/w",
        "c.ipynb",
    )
    assert (
        m["id"] == "ikeda0516/casmi-own-swap"
        and m["is_private"]
        and m["dataset_sources"] == ["x/y", "ikeda0516/w"]
        and "id_no" not in m
    )
    assert m["enable_gpu"] and not m["enable_internet"]


def test_the_real_public_notebook_can_be_patched():
    b = R / "competition/code/public/casmi26-l4-lam035"
    if not b.exists():
        pytest.skip("public notebook not on disk")
    meta = json.loads((b / "kernel-metadata.json").read_text())
    nb = json.loads((b / meta["code_file"]).read_text())
    out, sha = S.patch_notebook(nb, "casmi26-fpnet-ftnobce")
    assert len(sha) == 64
