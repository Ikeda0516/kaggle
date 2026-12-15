"""tools/cbox_unzip.py (11-16): the unpacker of untrusted Kaggle downloads; it runs inside tools/dbox.sh's box on DL-BoxII (tests/test_dbox.py).
(The local Docker wrapper tools/cbox.sh was removed 11-16: the local ext4 is a vhdx on C: with 35 GB left, the datasets do not fit.)"""

import os, stat, subprocess, sys, zipfile
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "tools"))
import cbox_unzip as U


def mkzip(p, entries):
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in entries:
            if isinstance(name, zipfile.ZipInfo):
                z.writestr(name, data)
            else:
                z.writestr(name, data)


def test_safe_rel():
    assert (
        U.safe_rel("a/b.txt") == "a/b.txt"
        and U.safe_rel("a//b/./c") == "a/b/c"
    )
    for bad in (
        "../x",
        "a/../../x",
        "/etc/passwd",
        "a/..",
        "",
        "C:\\x\\..\\y",
        "a\\..\\..\\b",
        "a/\x00b",
        "..",
        "a/" + "n" * 300,
    ):
        assert U.safe_rel(bad) is None, bad
    assert (
        U.safe_rel("dir/") is None
    )  # directories are made from the files' paths


def test_unzip_keeps_plain_files_and_drops_the_rest(tmp_path):
    link = zipfile.ZipInfo("data/link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    exe = zipfile.ZipInfo("data/run.sh")
    exe.external_attr = (stat.S_IFREG | 0o755) << 16
    mkzip(
        tmp_path / "a.zip",
        [
            ("data/x.parquet", b"x" * 100),
            ("../evil.txt", b"e"),
            ("/abs.txt", b"a"),
            (link, "/etc/passwd"),
            (exe, b"#!/bin/sh\n"),
            ("data/sub/y.npy", b"y" * 10),
        ],
    )
    out = tmp_path / "out"
    out.mkdir()
    rep = U.unzip(tmp_path / "a.zip", out, budget=10_000)
    assert sorted(
        str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()
    ) == ["data/run.sh", "data/sub/y.npy", "data/x.parquet"]
    assert not (tmp_path / "evil.txt").exists() and not any(
        p.is_symlink() for p in out.rglob("*")
    )
    assert rep["kept"] == 3 and rep["dropped"] == 3 and rep["bytes"] == 120
    assert not os.access(
        out / "data/run.sh", os.X_OK
    )  # nothing comes out executable
    assert (out / "data/x.parquet").read_bytes() == b"x" * 100


def test_unzip_refuses_over_budget_too_many_entries_and_bombs(tmp_path):
    mkzip(
        tmp_path / "big.zip",
        [("a.bin", b"\0" * 5000), ("b.bin", b"\0" * 5000)],
    )
    out = tmp_path / "o1"
    out.mkdir()
    with pytest.raises(U.Refused, match="budget"):
        U.unzip(tmp_path / "big.zip", out, budget=6000)
    assert not any(out.iterdir())  # refused before anything is written
    with pytest.raises(U.Refused, match="entries"):
        U.unzip(tmp_path / "big.zip", out, budget=10**9, max_entries=1)
    mkzip(tmp_path / "bomb.zip", [("z.bin", b"\0" * 5_000_000)])
    with pytest.raises(U.Refused, match="ratio"):
        U.unzip(tmp_path / "bomb.zip", out, budget=10**9, max_ratio=100)
    U.unzip(
        tmp_path / "bomb.zip",
        out,
        budget=10**9,
        max_ratio=100,
        ratio_floor=10_000_000,
    )  # small archives are exempt below the floor
    assert (out / "z.bin").stat().st_size == 5_000_000


def test_unzip_stops_when_the_real_size_exceeds_the_declared_one(tmp_path):
    mkzip(tmp_path / "a.zip", [("a.bin", b"a" * 4000)])
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(U.Refused, match="longer"):
        U.unzip(
            tmp_path / "a.zip", out, budget=10**6, _declared={"a.bin": 100}
        )
    assert not (out / "a.bin").exists()


def test_main_unpacks_every_zip_of_the_input_directory(tmp_path):
    i = tmp_path / "in"
    o = tmp_path / "out"
    i.mkdir()
    o.mkdir()
    mkzip(i / "one.zip", [("f1.txt", b"1")])
    mkzip(i / "two.zip", [("d/f2.txt", b"2"), ("inner.zip", b"PK not opened")])
    (i / "plain.csv").write_text("a,b\n")
    assert U.main([str(i), str(o), "--budget_gb", "1"]) == 0
    assert (
        (o / "f1.txt").read_bytes() == b"1"
        and (o / "d/f2.txt").exists()
        and (o / "inner.zip").exists()
    )  # nested archives stay closed
    assert (
        (o / "plain.csv").read_text() == "a,b\n"
    )  # a file that is not an archive is copied as it is
    assert "kept" in (o / "_cbox_unzip.txt").read_text()


# ---------------------------------------------------------------- 11-16 review of the unpacker
def test_names_with_control_characters_or_the_reports_name_are_dropped(
    tmp_path,
):
    for bad in (
        "a\nb.txt",
        "a\x1bb",
        "_cbox_unzip.txt",
        "_cbox_unzip.txt/x",
        "a\x7f",
    ):
        assert U.safe_rel(bad) is None, repr(bad)
    assert U.safe_rel("d/_cbox_unzip.txt") == "d/_cbox_unzip.txt"


def test_a_broken_archive_does_not_stop_the_others_and_leaves_nothing_behind(
    tmp_path,
):
    i = tmp_path / "in"
    o = tmp_path / "out"
    i.mkdir()
    o.mkdir()
    mkzip(
        i / "a_bad.zip",
        [("good_first.bin", b"g" * 5000), ("second.bin", b"s" * 5000)],
    )
    raw = bytearray((i / "a_bad.zip").read_bytes())
    k = raw.rfind(b"second.bin", 0, raw.find(b"PK\x01\x02"))
    raw[k + 12 : k + 20] = b"\xff" * 8  # corrupt the 2nd member's data
    (i / "a_bad.zip").write_bytes(bytes(raw))
    mkzip(i / "b_ok.zip", [("ok.txt", b"ok")])
    assert (
        U.main([str(i), str(o), "--budget_gb", "1", "--keep_free_gb", "0"])
        == 3
    )
    rep = (o / "_cbox_unzip.txt").read_text()
    assert (
        "a_bad.zip: REFUSED" in rep
        and "b_ok.zip: kept 1" in rep
        and (o / "ok.txt").read_bytes() == b"ok"
    )
    assert (
        not (o / "good_first.bin").exists() and not (o / "second.bin").exists()
    )  # nothing of the refused archive stays


def test_the_budget_is_shared_by_all_archives_and_counts_written_bytes(
    tmp_path,
):
    i = tmp_path / "in"
    o = tmp_path / "out"
    i.mkdir()
    o.mkdir()
    import random

    rnd = random.Random(0)
    for n in range(4):
        mkzip(
            i / f"z{n}.zip",
            [(f"f{n}.bin", bytes(rnd.getrandbits(8) for _ in range(400_000)))],
        )
    assert (
        U.main(
            [
                str(i),
                str(o),
                "--budget_gb",
                str(1_000_000 / (1 << 30)),
                "--keep_free_gb",
                "0",
            ]
        )
        == 3
    )
    assert (
        sum(p.stat().st_size for p in o.glob("*.bin")) <= 1_000_000
        and len(list(o.glob("*.bin"))) == 2
    )


def test_nothing_is_written_through_a_link_or_over_an_existing_file(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(str(outside), out / "d")
    (out / "x.txt").write_text("old")
    mkzip(
        tmp_path / "a.zip",
        [("d/evil.txt", b"e"), ("x.txt", b"new"), ("fine.txt", b"f")],
    )
    r = U.unzip(tmp_path / "a.zip", out, budget=10_000)
    assert (
        not any(outside.iterdir())
        and (out / "x.txt").read_text() == "old"
        and (out / "fine.txt").read_bytes() == b"f"
        and r["kept"] == 1
        and r["dropped"] == 2
    )


def test_only_stored_and_deflated_members(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    with zipfile.ZipFile(tmp_path / "b.zip", "w", zipfile.ZIP_BZIP2) as z:
        z.writestr("a.bin", b"\0" * 100000)
    with pytest.raises(U.Refused, match="compression method"):
        U.unzip(tmp_path / "b.zip", out, budget=10**9)
    assert not any(out.iterdir())
