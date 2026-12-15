"""tools/idea_gate.py (11-17): the unattended idea run's proposals (untrusted text) -> backlog / judge / PLAN lines, only through fixed
templates with whitelisted keys and bounded numbers."""

import os, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import idea_gate as G

HDR = "id\ttool\tpreset\toverrides\tref\trule\thypothesis\n"


def rows(*lines):
    return HDR + "".join(l + "\n" for l in lines)


def test_a_good_fprank_row_becomes_fixed_template_lines():
    acc, rej = G.gate(
        rows(
            "1\tfprank\tfr10k_wide_nobce\tlr=2e-4 k=63\tfr_base_e8\tC\tlower lr helps the wide model"
        ),
        "1117",
        refs={"fr10k_wide_nobce_e8"},
    )
    assert not rej and len(acc) == 1
    a = acc[0]
    assert a["name"] == "ai1117_1_fr" and a["machine"] == "any"
    assert a["cmd"] == (
        "CASMI_WORK=$HOME/kg/casmi/work_p10k timeout 32400 $PY tools/fprank.py train --tag ai1117_1_fr --d 512 --layers 6 --heads 8 --epochs 8 --k 63 "
        "--w_bce 0 --lr 0.0002 --fast && cp -r $HOME/kg/casmi/work_p10k/fp/ai1117_1_fr $HOME/kg/casmi/work/fp/"
    )
    assert (
        a["judge"] == "ai1117_1_fr\tfr10k_wide_nobce_e8\twork\tB"
    )  # the row's own ref / rule are ignored


def test_fpft_and_sim_presets():
    acc, rej = G.gate(
        rows(
            "a\tfpft\tft_nobce\tlr=2e-5 fold=3 epochs=0.5\tft_nobce_e1\tC\tx",
            "b\tfprank\tfs10ks_wide_nobce\tepochs=5\tfs10k_wide_nobce_strict_e8\tB\ty",
        ),
        "1117",
        refs={"ft_nobce_e1", "fs10k_wide_nobce_strict_e8"},
    )
    assert not rej and [x["machine"] for x in acc] == ["dlbox", "dlbox"]
    assert (
        acc[0]["cmd"]
        == "timeout 32400 bash tools/fpft_run.sh ai1117_1_ft --ckpt /kaggle/input/foldsafe/fpnet_fold3.pt --epochs 0.5 --w_bce 0 --lr 2e-05 --fast"
    )
    assert (
        acc[0]["judge"].endswith("\twork_p10k\tC")
        and "work_sim10k_strict" in acc[1]["cmd"]
    )


@pytest.mark.parametrize(
    "bad",
    [
        "1\tfprank\tfr10k_wide_nobce\tlr=1\tfr10k_wide_nobce_e8\tB\tlr too big",
        "1\tfprank\tfr10k_wide_nobce\tlr=1e-4;rm -rf /\tfr10k_wide_nobce_e8\tB\tinjection",
        "1\tfprank\tfr10k_wide_nobce\tcmd=ls\tfr10k_wide_nobce_e8\tB\tunknown key",
        "1\tfprank\tfr10k_wide_nobce\td=500 heads=8\tfr10k_wide_nobce_e8\tB\td not divisible",
        "1\tfprank\tfr10k_wide_nobce\tk=$(id)\tfr10k_wide_nobce_e8\tB\tsubst",
        "1\tbash\tfr10k_wide_nobce\t\tfr10k_wide_nobce_e8\tB\tunknown tool",
        "1\tfprank\tother\t\tfr10k_wide_nobce_e8\tB\tunknown preset",
        "1\tfprank\tfr10k_wide_nobce\td=768 layers=8 epochs=12\tx\tB\ttoo large",
        "1\tfprank\tfr10k_wide_nobce\td=1024 heads=8\tx\tB\tover the d range",
        "1\tfpft\tft_nobce\tepochs=1.5 bs=64\tx\tC\ttoo long",
        "1\tfprank\tfs10ks_wide_nobce\t\tx\tB\tpreset reference without scores",
        "1\tfpft\tft_nobce\tfold=7\tft_nobce_e1\tC\tbad fold",
        "1\tfprank\tfr10k_wide_nobce\tepochs=8 epochs=9\tfr10k_wide_nobce_e8\tB\tduplicate key",
        "1\tfprank\tfr10k_wide_nobce\tlr=nan\tfr10k_wide_nobce_e8\tB\tnan",
    ],
)
def test_bad_rows_are_rejected(bad):
    acc, rej = G.gate(
        rows(bad), "1117", refs={"fr10k_wide_nobce_e8", "ft_nobce_e1"}
    )
    assert acc == [] and len(rej) == 1


def test_limits_hypothesis_cleaning_and_merge_drops_fast():
    many = [
        f"{i}\tfprank\tfr10k_wide_nobce\tk={10 + i}\tfr10k_wide_nobce_e8\tB\th{i}"
        for i in range(10)
    ]
    acc, rej = G.gate(
        rows(*many), "1117", refs={"fr10k_wide_nobce_e8"}, max_rows=6
    )
    assert len(acc) == 6 and len(rej) == 4
    acc, _ = G.gate(
        rows(
            "1\tfprank\tfr10k_wide_nobce\tmerge_p=0.3\tfr10k_wide_nobce_e8\tB\t\x1b[31mred‮"
            + "x" * 900
        ),
        "1117",
        refs={"fr10k_wide_nobce_e8"},
    )
    assert "--fast" not in acc[0]["cmd"] and "--merge_p 0.3" in acc[0]["cmd"]
    h = acc[0]["hypothesis"]
    assert len(h) <= 300 and "\x1b" not in h and "‮" not in h


def test_read_untrusted_refuses_links_and_big_files(tmp_path):
    (tmp_path / "a.tsv").write_text(HDR)
    assert G.read_untrusted(tmp_path / "a.tsv") == HDR
    os.symlink(tmp_path / "a.tsv", tmp_path / "l.tsv")
    assert G.read_untrusted(tmp_path / "l.tsv") is None
    (tmp_path / "big.tsv").write_text("x" * 300_000)
    assert G.read_untrusted(tmp_path / "big.tsv", limit=200_000) is None
    assert G.read_untrusted(tmp_path / "missing.tsv") is None


def test_used_names_are_not_reused():
    acc, _ = G.gate(
        rows("1\tfprank\tfr10k_wide_nobce\t\tfr10k_wide_nobce_e8\tB\th"),
        "1117",
        refs={"fr10k_wide_nobce_e8"},
        taken={"ai1117_1_fr"},
    )
    assert acc[0]["name"] == "ai1117_2_fr"


def test_a_configuration_that_exists_is_rejected():
    old = (
        "CASMI_WORK=$HOME/kg/casmi/work_p10k $PY tools/fprank.py train --tag fr10k_wide_nobce_mg_e8b --d 512 --layers 6 --heads 8 --epochs 8 "
        "--k 31 --w_bce 0 --merge_p 0.3 && cp -r x y"
    )
    acc, rej = G.gate(
        rows(
            "1\tfprank\tfr10k_wide_nobce\tmerge_p=0.3\tx\tB\th",
            "2\tfprank\tfr10k_wide_nobce\tk=63\tx\tB\th",
            "3\tfprank\tfr10k_wide_nobce\tk=63.0\tx\tB\tdup in the file",
        ),
        "1117",
        refs={"fr10k_wide_nobce_e8"},
        seen={G.signature(old)},
    )
    assert [a["overrides"] for a in acc] == ["k=63"] and len(rej) == 2
    assert G.signature(
        "timeout 32400 bash tools/fpft_run.sh a --ckpt c --epochs 1 --fast"
    ) == G.signature("bash tools/fpft_run.sh b --ckpt c --epochs 1.0")
