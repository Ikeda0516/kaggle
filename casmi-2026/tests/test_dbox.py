"""tools/dbox.sh + tools/dbox_export.py (11-16): the keyless, network-less box on DL-BoxII (bubblewrap) for the public pipeline and its datasets.
Dry mode (DBOX_DRY=1) prints the command one argument per line, so the tests see word boundaries."""

import os, subprocess, sys
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "tools"))
import dbox_export as X


def dry(*args, base=None, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("DBOX_")}
    e.update(DBOX_DRY="1", DBOX_BASE=str(base), **env)
    r = subprocess.run(
        ["bash", str(R / "tools/dbox.sh"), *args],
        capture_output=True,
        text=True,
        env=e,
    )
    return r, r.stdout.split("\n")


def pairs(a, opt, n=2):
    """the n arguments after each occurrence of opt"""
    return [tuple(a[i + 1 : i + 1 + n]) for i, x in enumerate(a) if x == opt]


@pytest.fixture
def base(tmp_path):
    for d in (
        "zip/ds1",
        "in/ds1",
        "in/ds2",
        "in/comp",
        "run/r1/work",
        "env/bin",
    ):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "zip/ds1/a.zip").write_bytes(b"")
    return tmp_path


def test_unzip_command(base):
    (base / "in/ds1").rmdir()
    r, a = dry("unzip", "ds1", base=base)
    assert r.returncode == 0, r.stderr
    assert (
        "--unshare-net" in a
        and "--unshare-user" in a
        and "--unshare-pid" in a
        and "--die-with-parent" in a
        and "--new-session" in a
    )
    assert (str(base / "zip/ds1"), "/in") in pairs(a, "--ro-bind") and (
        str(base / "in/ds1"),
        "/out",
    ) in pairs(a, "--bind")
    assert [p for p in pairs(a, "--bind")] == [
        (str(base / "in/ds1"), "/out")
    ] and "--tmpfs" not in a  # one writable place
    assert a[
        a.index("--", a.index("bwrap")) - 4 : a.index("--", a.index("bwrap"))
    ] == ["--remount-ro", "/dev", "--remount-ro", "/"]
    pre = a[: a.index("bwrap")]
    assert (
        "--nproc=16384" in pre
        and any(x.startswith("--as=") for x in pre)
        and any(x.startswith("--fsize=") for x in pre)
    )
    assert (
        pre[pre.index("choom") : pre.index("choom") + 4]
        == ["choom", "-n", "1000", "--"]
        and a[a.index("--seccomp") + 1] == "9"
    )
    assert any(
        s.endswith("tools/cbox_unzip.py") and t == "/tool/cbox_unzip.py"
        for s, t in pairs(a, "--ro-bind")
    )
    i = len(a) - 1 - a[::-1].index("/tool/cbox_unzip.py")
    assert (
        a[i - 2 : i] == ["/usr/bin/python3", "-I"] and "--keep_free_gb" in a
    )  # the command, after the mounts
    assert not any("nvidia" in x for x in a)  # no GPU for unpacking
    env = a[: a.index("bwrap")]
    assert env[:2] == ["env", "-i"] and not any(
        x.startswith(("SSH_", "KAGGLE", "HF_TOKEN")) for x in env
    )


def test_run_command(base):
    r, a = dry(
        "run",
        "r1",
        "--gpu",
        "1",
        "--mount",
        "comp:/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra",
        "--mount",
        "ds2:/kaggle/input/ds2",
        "--hours",
        "9",
        "--",
        "python",
        "-I",
        "x.py",
        "--unshare-net=no",
        base=base,
    )
    assert r.returncode == 0, r.stderr
    ro = pairs(a, "--ro-bind")
    rw = pairs(a, "--bind")
    assert (
        str(base / "in/comp"),
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra",
    ) in ro and (str(base / "in/ds2"), "/kaggle/input/ds2") in ro
    assert sorted(rw) == sorted(
        [
            (str(base / "run/r1/work"), "/kaggle/working"),
            (str(base / "run/r1/tmp"), "/tmp"),
        ]
    )  # the only writable places...
    assert pairs(a, "--tmpfs", 1) == [
        ("/dev/shm",)
    ]  # ...besides /dev/shm (Python's semaphores)
    b4 = a.index("--", a.index("bwrap"))
    assert (
        a[b4 - 4 : b4] == ["--remount-ro", "/dev", "--remount-ro", "/"]
        and a[a.index("--seccomp") + 1] == "9"
    )
    assert (
        str(base / "env"),
        str(base / "env"),
    ) in ro and "--unshare-net" in a
    sep = a.index("--", a.index("bwrap"))
    assert (
        a[sep + 1 : sep + 4] == ["timeout", "-k", "60"]
        and a[sep + 4] == str(9 * 3600)
        and a[sep + 5 : sep + 9]
        == ["python", "-I", "x.py", "--unshare-net=no"]
    )
    assert "--chdir" in a and a[a.index("--chdir") + 1] == "/kaggle/working"
    env = a[: a.index("bwrap")]
    assert (
        "CUDA_VISIBLE_DEVICES=0" in env
        and "HOME=/tmp" in env
        and any(x.startswith("PATH=" + str(base / "env/bin")) for x in env)
    )
    # nothing of the home directory, no key, no repository
    srcs = [s for s, _ in ro + rw]
    home = os.path.expanduser("~")
    uvpy = (
        home + "/.local/share/uv/python"
    )  # the one deliberate bind below the home directory
    assert not any(
        (
            s == home
            or s.startswith(home + "/.")
            or "/.ssh" in s
            or "/.kaggle" in s
            or "ntl_keys" in s
            or s.endswith("/casmi")
            or s.endswith("/ntl")
        )
        and s != uvpy
        for s in srcs
    )
    pre = a[: a.index("bwrap")]
    assert (
        "--core=0" in pre
        and any(x.startswith("--fsize=") for x in pre)
        and "choom" in pre
    )
    # without --gpu no GPU device
    r, a = dry("run", "r1", "--", "true", base=base)
    assert (
        r.returncode == 0
        and not any("nvidia" in x for x in a)
        and "CUDA_VISIBLE_DEVICES=" in a[: a.index("bwrap")]
    )


def test_bad_arguments_are_refused(base):
    ok = lambda *args: dry(*args, base=base)[0].returncode == 0
    assert ok("run", "r1", "--", "true")
    assert (
        not ok("unzip", "../x")
        and not ok("unzip", "nosuch")
        and not ok("run", "..", "--", "true")
        and not ok("run", "nosuch", "--", "true")
    )
    (base / "in/ds1/f").write_text("x")
    assert not ok("unzip", "ds1")  # not empty: refused
    assert not ok(
        "run", "r1", "--mount", "../../etc:/kaggle/input/e", "--", "true"
    )
    assert not ok("run", "r1", "--mount", "ds1:/etc", "--", "true") and not ok(
        "run", "r1", "--mount", "ds1:/kaggle/input/../working", "--", "true"
    )
    assert not ok(
        "run", "r1", "--mount", "ds1:/kaggle/input", "--", "true"
    ) and not ok(
        "run", "r1", "--mount", "nosuch:/kaggle/input/x", "--", "true"
    )
    for h in ("0", "08", "99", "-1", "1e3", "99999999999999999999"):
        assert not ok("run", "r1", "--hours", h, "--", "true"), h
    for g in ("all", "3", "-1", "0,0", "0,1,2", "3,1", "1,", ",1", "0;1"):
        assert not ok("run", "r1", "--gpu", g, "--", "true"), g
    assert (
        not ok("run", "r1")
        and not ok("run", "r1", "--")
        and not ok("run", "r1", "--bogus", "1", "--", "true")
    )
    assert not ok(
        "run", "r1", "--", "--kill-after=0", "true"
    )  # timeout would read it as its own option
    os.symlink("/etc", base / "in/lnk")
    assert not ok("run", "r1", "--mount", "lnk:/kaggle/input/x", "--", "true")
    os.symlink(str(base / "run/r1"), base / "run/r2")
    assert not ok("run", "r2", "--", "true")  # a link is never a run directory
    (base / "run/r3").mkdir()
    os.symlink("/etc", base / "run/r3/work")
    assert not ok("run", "r3", "--", "true")


def test_unzip_of_an_empty_existing_directory_is_allowed(base):
    assert dry("unzip", "ds1", base=base)[0].returncode == 0


# ---------------------------------------------------------------- export: what the box wrote is read through this only
def test_export_copies_a_plain_file(tmp_path):
    w = tmp_path / "work"
    (w / "sub").mkdir(parents=True)
    (w / "sub/submission.csv").write_text("molecule_id,smiles\n")
    X.export(str(w), "sub/submission.csv", str(tmp_path / "out.csv"), 1000)
    assert (
        tmp_path / "out.csv"
    ).read_text() == "molecule_id,smiles\n" and oct(
        (tmp_path / "out.csv").stat().st_mode & 0o777
    ) == "0o644"


def test_export_refuses_links_special_files_and_big_files(tmp_path):
    w = tmp_path / "work"
    w.mkdir()
    secret = tmp_path / "secret"
    secret.write_text("key")
    os.symlink(str(secret), w / "link.csv")
    (w / "d").mkdir()
    os.symlink(str(tmp_path), w / "dl")
    (w / "big").write_bytes(b"x" * 2000)
    (w / "real").write_text("r")
    os.link(w / "real", w / "hard")
    os.mkfifo(w / "fifo")
    for rel in (
        "link.csv",
        "dl/secret",
        "big",
        "hard",
        "fifo",
        "../secret",
        "/etc/passwd",
        "d",
        "nosuch",
        "d/../real",
        "",
    ):
        with pytest.raises(X.Refused):
            X.export(str(w), rel, str(tmp_path / "o"), 1000)
        assert not (tmp_path / "o").exists(), rel
    os.symlink(str(w), tmp_path / "wl")
    with pytest.raises(X.Refused):
        X.export(
            str(tmp_path / "wl"), "real", str(tmp_path / "o"), 1000
        )  # the root itself must be a real directory


def test_export_main(tmp_path):
    w = tmp_path / "work"
    w.mkdir()
    (w / "a.json").write_text("{}")
    assert (
        X.main([str(w), "a.json", str(tmp_path / "a.json"), "--max_mb", "1"])
        == 0
        and (tmp_path / "a.json").exists()
    )
    assert (
        X.main([str(w), "nosuch", str(tmp_path / "b"), "--max_mb", "1"]) == 3
    )


# ---------------------------------------------------------------- tools/base_run.sh: the public pipeline's mounts
DS = [
    "dmitriigluzdov__casmi26-fold-safe-fpnet",
    "dmitriigluzdov__casmi26-natural-product-knowledge-table",
    "dmitriigluzdov__casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov__casmi26-pubchem-popularity-prior",
    "dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets",
    "sanpier__casmi-spectrum-model-v1",
    "takumuhata__casmi26-extlib",
    "samartalwar__casmi-2026-spectral-library-massbankharmonized",
    "metric__rdkit-2026-3-3-wheel",
    "kernel__popwenman__casmi26-scorer-train-v80",
]


def base_run(base, *args, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("DBOX_")}
    e.pop("CUDA_VISIBLE_DEVICES", None)
    e.update(DBOX_DRY="1", DBOX_BASE=str(base), **env)
    r = subprocess.run(
        ["bash", str(R / "tools/base_run.sh"), *args],
        capture_output=True,
        text=True,
        env=e,
    )
    return r, r.stdout.split("\n")


def test_base_run_mounts_the_pipelines_inputs_where_it_looks_for_them(base):
    for d in DS + ["cv1_comp"]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    r, a = base_run(base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="2")
    assert r.returncode == 0, r.stderr
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert ro[
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"
    ] == str(base / "in/cv1_comp")
    for slug in (
        "casmi26-fold-safe-fpnet",
        "casmi26-natural-product-knowledge-table",
        "casmi26-natural-product-panel-benchmark",
        "casmi26-pubchem-popularity-prior",
        "casmi26-attributed-v4g-reproduction-assets",
    ):
        assert ro[f"/kaggle/input/datasets/dmitriigluzdov/{slug}"] == str(
            base / "in" / f"dmitriigluzdov__{slug}"
        )
    assert ro[
        "/kaggle/input/datasets/sanpier/casmi-spectrum-model-v1"
    ].endswith("sanpier__casmi-spectrum-model-v1")
    assert ro[
        "/kaggle/input/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized"
    ].endswith("massbankharmonized")
    assert ro[
        "/kaggle/input/notebooks/popwenman/casmi26-scorer-train-v80"
    ].endswith("kernel__popwenman__casmi26-scorer-train-v80")
    assert (
        "/dev/nvidia2" in a
        and "CUDA_VISIBLE_DEVICES=0" in a[: a.index("bwrap")]
    )
    sep = a.index("--", a.index("bwrap"))
    cmd = a[sep + 1 :]
    assert (
        cmd[:3] == ["timeout", "-k", "60"]
        and "nbconvert" in cmd
        and "--execute" in cmd
        and "nb.ipynb" in cmd
    )


def test_base_run_can_mount_another_copy_of_the_v4g_assets(base):
    for d in DS + ["cv1_comp", "v4g_ft0"]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    r, a = base_run(
        base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="1", BASE_V4G="v4g_ft0"
    )
    assert r.returncode == 0, r.stderr
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert ro[
        "/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
    ] == str(base / "in/v4g_ft0")
    assert (
        sum(
            1
            for t in ro
            if t.endswith("casmi26-attributed-v4g-reproduction-assets")
        )
        == 1
    )
    r, _ = base_run(
        base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="1", BASE_V4G="../x"
    )
    assert r.returncode != 0


def test_run_with_two_gpus(base):
    """11-18: the 0.495 notebook runs FRIGID on the second GPU (CUDA_VISIBLE_DEVICES=1 inside): both devices, numbered 0,1 inside"""
    r, a = dry("run", "r1", "--gpu", "2,0", "--", "true", base=base)
    assert r.returncode == 0, r.stderr
    assert (
        "/dev/nvidia2" in a
        and "/dev/nvidia0" in a
        and "/dev/nvidia1" not in a
        and "CUDA_VISIBLE_DEVICES=0,1" in a[: a.index("bwrap")]
    )


def test_base_run_extra_datasets_and_a_second_gpu(base):
    """11-18: BASE_EXTRA mounts more owner__slug datasets where Kaggle puts them; BASE_GPU2 adds a second GPU (not the worker's)"""
    for d in DS + [
        "cv1_comp",
        "heliosli__casmi26-rr-v3",
        "heliosli__casmi26-frigid-e1",
    ]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    r, a = base_run(
        base,
        "cv1",
        "cv1_comp",
        CUDA_VISIBLE_DEVICES="1",
        BASE_EXTRA="heliosli__casmi26-rr-v3 heliosli__casmi26-frigid-e1",
        BASE_GPU2="2",
    )
    assert r.returncode == 0, r.stderr
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert ro["/kaggle/input/datasets/heliosli/casmi26-rr-v3"] == str(
        base / "in/heliosli__casmi26-rr-v3"
    )
    assert ro["/kaggle/input/datasets/heliosli/casmi26-frigid-e1"] == str(
        base / "in/heliosli__casmi26-frigid-e1"
    )
    assert (
        "/dev/nvidia1" in a
        and "/dev/nvidia2" in a
        and "CUDA_VISIBLE_DEVICES=0,1" in a[: a.index("bwrap")]
    )
    bad = lambda **e: (
        base_run(base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="1", **e)[
            0
        ].returncode
        != 0
    )
    assert (
        bad(BASE_GPU2="1") and bad(BASE_GPU2="3") and bad(BASE_GPU2="0,2")
    )  # the worker's own GPU / no such GPU / one only
    assert (
        bad(BASE_EXTRA="../x")
        and bad(BASE_EXTRA="heliosli__nosuch")
        and bad(BASE_EXTRA="noowner")
        and bad(BASE_EXTRA="a__b__c")
    )


def test_base_run_only_mounts_exactly_the_listed_datasets(base):
    """11-18: BASE_ONLY=1 mounts the competition and BASE_EXTRA only (the 0.495 notebook finds two model bundles when the 0.492 set is mounted too)"""
    for d in DS + ["cv1_comp", "heliosli__casmi26-rr-v3"]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    ex = "heliosli__casmi26-rr-v3 dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets"
    r, a = base_run(
        base,
        "cv1",
        "cv1_comp",
        CUDA_VISIBLE_DEVICES="1",
        BASE_EXTRA=ex,
        BASE_ONLY="1",
    )
    assert r.returncode == 0, r.stderr
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    ki = sorted(t for t in ro if t.startswith("/kaggle/input"))
    assert ki == sorted(
        [
            "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra",
            "/kaggle/input/datasets/heliosli/casmi26-rr-v3",
            "/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        ]
    )
    assert (
        base_run(
            base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="1", BASE_ONLY="2"
        )[0].returncode
        != 0
    )


def test_base_run_kernel_outputs(base):
    """11-22 (H-498): BASE_KERNELS mounts kernel outputs $B/in/kernel__owner__slug at /kaggle/input/notebooks/owner/slug (the 0.498 notebook
    with BASE_ONLY=1 needs popwenman's scorer kernel)"""
    for d in [
        "cv1_comp",
        "heliosli__casmi26-rr-v3",
        "kernel__popwenman__casmi26-scorer-train-v80",
    ]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    r, a = base_run(
        base,
        "cv1",
        "cv1_comp",
        CUDA_VISIBLE_DEVICES="1",
        BASE_EXTRA="heliosli__casmi26-rr-v3",
        BASE_ONLY="1",
        BASE_KERNELS="popwenman__casmi26-scorer-train-v80",
    )
    assert r.returncode == 0, r.stderr
    ki = sorted(
        t for s, t in pairs(a, "--ro-bind") if t.startswith("/kaggle/input")
    )
    assert ki == sorted(
        [
            "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra",
            "/kaggle/input/datasets/heliosli/casmi26-rr-v3",
            "/kaggle/input/notebooks/popwenman/casmi26-scorer-train-v80",
        ]
    )
    for b in ("../x", "a__b__c", "noowner", "popwenman__nosuch"):
        assert (
            base_run(
                base,
                "cv1",
                "cv1_comp",
                CUDA_VISIBLE_DEVICES="1",
                BASE_ONLY="1",
                BASE_KERNELS=b,
            )[0].returncode
            != 0
        ), b


def test_base_run_needs_a_gpu_the_notebook_and_every_dataset(base):
    for d in DS + ["cv1_comp"]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    assert (
        base_run(base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="2")[
            0
        ].returncode
        != 0
    )  # no nb.ipynb
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    assert (
        base_run(base, "cv1", "cv1_comp")[0].returncode != 0
    )  # no GPU given by the worker
    os.symlink("/etc/hostname", base / "run/cv1/work/nb2.ipynb")
    (base / "in" / DS[0]).rmdir()
    assert (
        base_run(base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="2")[
            0
        ].returncode
        != 0
    )


# ---------------------------------------------------------------- the seccomp filter, run by a small BPF interpreter
def bpf_run(prog, nr, arch=0xC000003E, arg0=0):
    import struct

    data = struct.pack("<iIQ6Q", nr, arch, 0, arg0, 0, 0, 0, 0, 0)
    pc = 0
    acc = 0
    for _ in range(1000):
        code, jt, jf, k = prog[pc]
        pc += 1
        if code == 0x20:
            acc = struct.unpack_from("<I", data, k)[0]
        elif code == 0x15:
            pc += jt if acc == k else jf
        elif code == 0x35:
            pc += jt if acc >= k else jf
        elif code == 0x45:
            pc += jt if acc & k else jf
        elif code == 0x06:
            return k
        else:
            raise AssertionError(code)
    raise AssertionError("no return")


def test_seccomp_filter():
    import dbox_seccomp as S

    prog = S.program()
    EPERM = 0x00050001
    ALLOW = 0x7FFF0000
    assert len(S.blob()) == 8 * len(prog) and len(prog) < 255
    for name in (
        "unshare",
        "setns",
        "mount",
        "ptrace",
        "keyctl",
        "bpf",
        "io_uring_setup",
        "userfaultfd",
        "init_module",
    ):
        assert bpf_run(prog, S.DENY[name]) == EPERM, name
    for nr in (0, 1, 2, 9, 57, 59, 60, 202, 257, 318):
        assert bpf_run(prog, nr) == ALLOW, (
            nr
        )  # read write open mmap fork execve exit futex openat getrandom
    assert (
        bpf_run(prog, 56, arg0=0x00010900 | 17) == ALLOW
    )  # clone for a thread
    assert (
        bpf_run(prog, 56, arg0=0x10000000 | 17) == EPERM
        and bpf_run(prog, 56, arg0=0x40000000) == EPERM
    )  # clone with a new user / net namespace
    assert bpf_run(prog, 435) == 0x00050000 | 38  # clone3 -> ENOSYS
    assert (
        bpf_run(prog, 1, arch=0x40000003) == 0x80000000
        and bpf_run(prog, 0x40000000 + 1) == EPERM
    )  # i386 killed, x32 refused


def test_export_does_not_write_through_a_planted_part_file_and_removes_a_stale_dest(
    tmp_path,
):
    w = tmp_path / "work"
    w.mkdir()
    (w / "a").write_text("new")
    victim = tmp_path / "victim"
    victim.write_text("keep")
    os.symlink(str(victim), tmp_path / "o.part")
    X.export(str(w), "a", str(tmp_path / "o"), 100)
    assert (
        victim.read_text() == "keep"
        and (tmp_path / "o").read_text() == "new"
        and not (tmp_path / "o").is_symlink()
    )
    with pytest.raises(X.Refused):
        X.export(str(w), "nosuch", str(tmp_path / "o"), 100)
    assert not (
        tmp_path / "o"
    ).exists()  # the older copy does not survive a refusal


# ---------------------------------------------------------------- tools/fpnet_run.sh: the public FPNet trainer in the box
def test_fpnet_run_command(base):
    for d in (
        "dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets",
        "dmitriigluzdov__casmi26-fold-safe-fpnet",
        "fpharness",
    ):
        (base / "in" / d).mkdir()
    e = {k: v for k, v in os.environ.items() if not k.startswith("DBOX_")}
    e.update(DBOX_DRY="1", DBOX_BASE=str(base), CUDA_VISIBLE_DEVICES="1")
    r = subprocess.run(
        [
            "bash",
            str(R / "tools/fpnet_run.sh"),
            "bf_long",
            "--max_steps",
            "250000",
            "--d",
            "512",
        ],
        capture_output=True,
        text=True,
        env=e,
    )
    assert r.returncode == 0, r.stderr
    a = r.stdout.split("\n")
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert (
        ro["/kaggle/input/fpharness"] == str(base / "in/fpharness")
        and ro["/kaggle/input/v4g"].endswith("v4g-reproduction-assets")
        and ro["/kaggle/input/foldsafe"].endswith("fold-safe-fpnet")
    )
    assert (
        ro["/kaggle/input/casmi_tools"] == str(base / "in/casmi_tools")
        and (base / "in/casmi_tools/fpnet_launch.py").read_text()
        == (R / "tools/fpnet_launch.py").read_text()
    )
    assert (str(base / "run/bf_long/work"), "/kaggle/working") in pairs(
        a, "--bind"
    ) and "/dev/nvidia1" in a
    cmd = a[a.index("--", a.index("bwrap")) + 1 :]
    assert cmd[4:] == [
        "python",
        "-I",
        "/kaggle/input/casmi_tools/fpnet_launch.py",
        "--tag",
        "bf_long",
        "--max_steps",
        "250000",
        "--d",
        "512",
        "",
    ]
    e.pop("CUDA_VISIBLE_DEVICES")
    assert (
        subprocess.run(
            ["bash", str(R / "tools/fpnet_run.sh"), "bf_long"],
            capture_output=True,
            text=True,
            env=e,
        ).returncode
        != 0
    )
    e["CUDA_VISIBLE_DEVICES"] = "1"
    assert (
        subprocess.run(
            ["bash", str(R / "tools/fpnet_run.sh"), "../x"],
            capture_output=True,
            text=True,
            env=e,
        ).returncode
        != 0
    )
    os.symlink("/etc", base / "run/evil")
    assert (
        subprocess.run(
            ["bash", str(R / "tools/fpnet_run.sh"), "evil"],
            capture_output=True,
            text=True,
            env=e,
        ).returncode
        != 0
    )


def test_fpnet_launch_builds_the_trainers_arguments(tmp_path, monkeypatch):
    import fpnet_launch as L

    assert L.plan(["--tag", "t", "--max_steps", "5"]) == (
        "/kaggle/input/foldsafe/train_fivefold.py",
        [
            "--code",
            "/kaggle/input/v4g/casmi26-v3-models/code",
            "--run",
            ".",
            "--tag",
            "t",
            "--max_steps",
            "5",
        ],
    )
    assert L.plan(
        [
            "eval",
            "--ckpt",
            "/kaggle/input/foldsafe/fpnet_fold0.pt",
            "--out",
            "e.json",
        ]
    ) == (
        "/kaggle/input/foldsafe/eval_ckpt.py",
        [
            "--code",
            "/kaggle/input/v4g/casmi26-v3-models/code",
            "--run",
            ".",
            "--ckpt",
            "/kaggle/input/foldsafe/fpnet_fold0.pt",
            "--out",
            "e.json",
        ],
    )


def test_fpft_run_command(base):
    for d in (
        "dmitriigluzdov__casmi26-attributed-v4g-reproduction-assets",
        "dmitriigluzdov__casmi26-fold-safe-fpnet",
        "ft_work",
    ):
        (base / "in" / d).mkdir()
    e = {k: v for k, v in os.environ.items() if not k.startswith("DBOX_")}
    e.update(DBOX_DRY="1", DBOX_BASE=str(base), CUDA_VISIBLE_DEVICES="0")
    r = subprocess.run(
        [
            "bash",
            str(R / "tools/fpft_run.sh"),
            "ft_x",
            "--ckpt",
            "/kaggle/input/foldsafe/fpnet_fold0.pt",
            "--epochs",
            "1",
        ],
        capture_output=True,
        text=True,
        env=e,
    )
    assert r.returncode == 0, r.stderr
    a = r.stdout.split("\n")
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert ro["/kaggle/input/ft_work"] == str(base / "in/ft_work") and ro[
        "/kaggle/input/casmi_tools"
    ] == str(base / "in/casmi_tools")
    assert {
        "fpft.py",
        "fpmodel.py",
        "fprank.py",
        "cv2.py",
        "clmodel.py",
        "libsearch.py",
        "specs.py",
    } <= set(os.listdir(base / "in/casmi_tools"))
    cmd = a[a.index("--", a.index("bwrap")) + 1 :]
    assert (
        cmd[4:12]
        == [
            "python",
            "-I",
            "/kaggle/input/casmi_tools/fpft.py",
            "--tag",
            "ft_x",
            "--work",
            "/kaggle/input/ft_work",
            "--out",
        ]
        and "--ckpt" in cmd
    )
    e.pop("CUDA_VISIBLE_DEVICES")
    assert (
        subprocess.run(
            ["bash", str(R / "tools/fpft_run.sh"), "ft_x"],
            capture_output=True,
            text=True,
            env=e,
        ).returncode
        != 0
    )


def test_base_run_substitutes_filtered_copies_of_default_datasets(base):
    """11-19 H-NP2: BASE_SUBST="orig=copy ..." mounts $B/in/copy where Kaggle mounts orig (filtered spectral libraries); bad names fail"""
    for d in DS + ["cv1_comp", "mb_np2a", "ext_np2a"]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    sub = "samartalwar__casmi-2026-spectral-library-massbankharmonized=mb_np2a takumuhata__casmi26-extlib=ext_np2a"
    r, a = base_run(
        base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="1", BASE_SUBST=sub
    )
    assert r.returncode == 0, r.stderr
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert ro[
        "/kaggle/input/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized"
    ] == str(base / "in/mb_np2a")
    assert ro["/kaggle/input/datasets/takumuhata/casmi26-extlib"] == str(
        base / "in/ext_np2a"
    )
    assert sum(1 for t in ro if t.endswith("casmi26-extlib")) == 1
    for bad in (
        "takumuhata__casmi26-extlib=../x",
        "nosuch__set=ext_np2a",
        "takumuhata__casmi26-extlib",
        "takumuhata__casmi26-extlib=a=b",
    ):
        r, _ = base_run(
            base, "cv1", "cv1_comp", CUDA_VISIBLE_DEVICES="1", BASE_SUBST=bad
        )
        assert r.returncode != 0, bad


def test_run_with_another_environment(base):
    """11-20 H-ICEFT: DBOX_ENV=env_mspred mounts $B/env_mspred (read-only, first in PATH) instead of $B/env; bad names fail"""
    (base / "env_mspred").mkdir()
    r, a = dry("run", "r1", "--", "true", base=base, DBOX_ENV="env_mspred")
    assert r.returncode == 0, r.stderr
    ro = pairs(a, "--ro-bind")
    env = a[: a.index("bwrap")]
    assert (str(base / "env_mspred"), str(base / "env_mspred")) in ro and (
        str(base / "env"),
        str(base / "env"),
    ) not in ro
    assert any(
        x.startswith("PATH=" + str(base / "env_mspred/bin")) for x in env
    )
    os.symlink(
        base / "env_mspred", base / "env_link"
    )  # a symlinked environment is refused (plain_dir)
    for bad in ("../env", "env/x", "", "nosuch", "env_link"):
        r, _ = dry("run", "r1", "--", "true", base=base, DBOX_ENV=bad)
        assert r.returncode != 0, bad


def test_base_run_only_substitutes_extra_datasets_and_kernel_outputs(base):
    """11-27 Trust CV v3 (PLAN.md): with BASE_ONLY=1, BASE_SUBST="orig=copy" also works for BASE_EXTRA items and for kernel outputs
    (key kernel__owner__slug): the chain's scorers retrained without the CV queries are mounted where the originals go"""
    for d in [
        "cv1_comp",
        "sanpier__casmi-spectrum-model-v1",
        "heliosli__casmi26-rr-v3",
        "kernel__popwenman__casmi26-scorer-train-v80",
        "kitlf_v1",
        "kitlf_v80",
    ]:
        (base / "in" / d).mkdir()
    (base / "run/cv1/work").mkdir(parents=True)
    (base / "run/cv1/work/nb.ipynb").write_text("{}")
    env = dict(
        CUDA_VISIBLE_DEVICES="1",
        BASE_ONLY="1",
        BASE_EXTRA="sanpier__casmi-spectrum-model-v1 heliosli__casmi26-rr-v3",
        BASE_KERNELS="popwenman__casmi26-scorer-train-v80",
    )
    r, a = base_run(
        base,
        "cv1",
        "cv1_comp",
        BASE_SUBST="sanpier__casmi-spectrum-model-v1=kitlf_v1 kernel__popwenman__casmi26-scorer-train-v80=kitlf_v80",
        **env,
    )
    assert r.returncode == 0, r.stderr
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert ro["/kaggle/input/datasets/sanpier/casmi-spectrum-model-v1"] == str(
        base / "in/kitlf_v1"
    )
    assert ro[
        "/kaggle/input/notebooks/popwenman/casmi26-scorer-train-v80"
    ] == str(base / "in/kitlf_v80")
    assert ro["/kaggle/input/datasets/heliosli/casmi26-rr-v3"] == str(
        base / "in/heliosli__casmi26-rr-v3"
    )
    assert sum(1 for t in ro if t.startswith("/kaggle/input")) == 4
    r, a = base_run(base, "cv1", "cv1_comp", **env)
    assert r.returncode == 0  # no BASE_SUBST: the originals
    assert dict((t, s) for s, t in pairs(a, "--ro-bind"))[
        "/kaggle/input/datasets/sanpier/casmi-spectrum-model-v1"
    ] == str(base / "in/sanpier__casmi-spectrum-model-v1")
    for bad in (
        "nosuch__set=kitlf_v1",
        "kernel__nosuch__k=kitlf_v80",
        "sanpier__casmi-spectrum-model-v1=../x",
        "sanpier__casmi-spectrum-model-v1=nosuchdir",
    ):
        assert (
            base_run(base, "cv1", "cv1_comp", BASE_SUBST=bad, **env)[
                0
            ].returncode
            != 0
        ), bad


def test_kit_run_mounts_the_kit_and_the_filtered_train(base):
    """11-27 Trust CV v3: tools/kit_run.sh TAG EPOCHS HOLD REFIT trains the scorer kit in the box on $B/in/trainlf_comp"""
    for d in ["sanpier__casmi-spectrum-model-v1", "trainlf_comp"]:
        (base / "in" / d).mkdir()
    (base / "run").mkdir(exist_ok=True)
    e = dict(
        os.environ, DBOX_BASE=str(base), DBOX_DRY="1", CUDA_VISIBLE_DEVICES="2"
    )
    r = subprocess.run(
        ["bash", str(R / "tools/kit_run.sh"), "kitlf_v80", "80", "5", "6"],
        capture_output=True,
        text=True,
        env=e,
    )
    assert r.returncode == 0, r.stderr
    a = r.stdout.splitlines()
    ro = dict((t, s) for s, t in pairs(a, "--ro-bind"))
    assert ro["/kaggle/input/datasets/sanpier/casmi-spectrum-model-v1"] == str(
        base / "in/sanpier__casmi-spectrum-model-v1"
    )
    assert ro[
        "/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra"
    ] == str(base / "in/trainlf_comp")
    cmd = a[a.index("--", a.index("bwrap")) + 1 :]
    assert (
        "/kaggle/input/casmi_tools/kit_train.py" in cmd
        and cmd[cmd.index("/kaggle/input/casmi_tools/kit_train.py") - 1]
        == "-I"
        and cmd[cmd.index("--epochs") + 1] == "80"
        and cmd[cmd.index("--refit_hours") + 1] == "6"
    )
    assert (base / "in/casmi_tools/kit_train.py").exists()
    for bad in (
        ["../x", "80", "5", "6"],
        ["t", "8x", "5", "6"],
        ["t", "80", "5"],
    ):
        assert (
            subprocess.run(
                ["bash", str(R / "tools/kit_run.sh")] + bad,
                capture_output=True,
                text=True,
                env=e,
            ).returncode
            != 0
        ), bad


def test_kit_run_on_this_machine_with_another_comp_and_extra_args(base):
    """11-27: KIT_RUNNER=lbox.sh runs the kit in the local Docker box; KIT_COMP names the competition directory; KIT_ARGS adds kit_train options"""
    for d in ["sanpier__casmi-spectrum-model-v1", "comp_local"]:
        (base / "in" / d).mkdir()
    (base / "run").mkdir(exist_ok=True)
    (base / "env/lib/python3.13/site-packages").mkdir(
        parents=True
    )  # lbox's mirrored environment
    e = dict(
        os.environ,
        DBOX_BASE=str(base),
        DBOX_DRY="1",
        LBOX_DRY="1",
        CUDA_VISIBLE_DEVICES="0",
        KIT_RUNNER="lbox.sh",
        KIT_COMP="comp_local",
        KIT_ARGS="--drop /kaggle/input/casmi_tools/kitlf_drop.json --refit_only_epochs 210",
    )
    r = subprocess.run(
        ["bash", str(R / "tools/kit_run.sh"), "kitlf_x1", "210", "3", "3"],
        capture_output=True,
        text=True,
        env=e,
    )
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert (
        out.startswith("docker")
        and str(base / "in/comp_local") in out
        and "--refit_only_epochs" in out
        and "kitlf_drop.json" in out
    )
    assert (
        "\n-P\n/kaggle/input/casmi_tools/kit_train.py" in out
    )  # PYTHONPATH=/env must count in lbox
    for bad in (
        dict(KIT_RUNNER="x.sh"),
        dict(KIT_COMP="../x"),
        dict(KIT_ARGS="--epochs 1; rm -rf /"),
    ):
        assert (
            subprocess.run(
                [
                    "bash",
                    str(R / "tools/kit_run.sh"),
                    "kitlf_x1",
                    "210",
                    "3",
                    "3",
                ],
                capture_output=True,
                text=True,
                env={**e, **bad},
            ).returncode
            != 0
        ), bad
