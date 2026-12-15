"""tools/offload_mm.sh: move listed files to the shared lab server.

The tests replace ssh with a local shell, so nothing leaves the
container.
"""

import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/offload_mm.sh"


@pytest.fixture
def box(tmp_path):
    repo, remote = tmp_path / "repo", tmp_path / "mm/offload"
    (repo / "bak_md").mkdir(parents=True)
    (repo / "logs").mkdir()
    (repo / "bak_md/a one.md").write_text("alpha\n")
    (repo / "bak_md/b.md").write_text("beta\n")
    (repo / "bak_md/keep.md").write_text("stays\n")
    fake = tmp_path / "ssh"
    fake.write_text('#!/bin/bash\nshift\nexec bash -c "$*"\n')
    fake.chmod(0o755)
    env = dict(
        os.environ,
        OFFLOAD_REPO=str(repo),
        OFFLOAD_REMOTE=str(remote),
        OFFLOAD_SSH=str(fake),
        OFFLOAD_TMP=str(tmp_path),
        OFFLOAD_TEST="1",
    )
    return repo, remote, fake, env


def run(env, *args, **extra):
    return subprocess.run(
        ["bash", str(TOOL), *args],
        capture_output=True,
        text=True,
        env={**env, **extra},
        timeout=60,
    )


def listing(repo, *paths):
    f = repo / "logs/list.txt"
    f.write_text("".join(p + "\n" for p in paths))
    return str(f)


def test_files_are_moved_only_after_the_read_back_matches(box):
    repo, remote, _, env = box
    lst = listing(repo, "bak_md/a one.md", "bak_md/b.md")
    r = run(env, "send", "notes_a", lst)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (repo / "bak_md/a one.md").exists()
    assert (repo / "bak_md/keep.md").read_text() == "stays\n"
    tar = remote / "notes_a.tar"
    assert stat.S_IMODE(tar.stat().st_mode) == 0o600
    assert stat.S_IMODE(remote.stat().st_mode) == 0o700
    log = (repo / "logs/cleanup_offload_notes_a.txt").read_text()
    assert "bak_md/a one.md" in log and "bak_md/b.md" in log
    assert "keep.md" not in log
    assert r.stderr == ""
    assert not list(repo.parent.glob("offload.*"))


def test_restore_returns_the_same_bytes_and_never_overwrites(box):
    repo, _, _, env = box
    lst = listing(repo, "bak_md/a one.md")
    assert run(env, "send", "notes_a", lst).returncode == 0
    assert run(env, "restore", "notes_a", "bak_md/a one.md").returncode == 0
    assert (repo / "bak_md/a one.md").read_text() == "alpha\n"
    (repo / "bak_md/a one.md").write_text("newer\n")
    r = run(env, "restore", "notes_a", "bak_md/a one.md")
    assert r.returncode != 0
    assert (repo / "bak_md/a one.md").read_text() == "newer\n"


@pytest.mark.parametrize("stage", ["sending", "reading back", "a flip"])
def test_a_damaged_copy_deletes_nothing(box, stage):
    repo, _, fake, env = box
    cut = {
        "sending": '*"cat >"*) head -c 600 | bash -c "$*"; exit 0;;',
        "reading back": (
            '*"cat >"*) exec bash -c "$*";; '
            '*"cat "*) bash -c "$*" | head -c 600; exit 0;;'
        ),
        "a flip": (
            '*"cat >"*) exec bash -c "$*";; '
            '*"cat "*) bash -c "$*" | sed "s/beta/betb/"; exit 0;;'
        ),
    }[stage]
    marker = fake.parent / "damaged"
    cut = cut.replace("exit 0;;", f"touch {marker}; exit 0;;")
    fake.write_text(
        f'#!/bin/bash\nshift\ncase "$*" in {cut} esac\nexec bash -c "$*"\n'
    )
    lst = listing(repo, "bak_md/a one.md", "bak_md/b.md")
    r = run(env, "send", "notes_a", lst)
    assert marker.exists()
    assert r.returncode != 0
    assert (repo / "bak_md/a one.md").exists()
    assert (repo / "bak_md/b.md").exists()


def test_an_existing_remote_name_is_never_replaced(box):
    repo, remote, _, env = box
    lst = listing(repo, "bak_md/b.md")
    remote.mkdir(parents=True)
    (remote / "notes_a.tar").write_text("older")
    assert run(env, "send", "notes_a", lst).returncode != 0
    assert (remote / "notes_a.tar").read_text() == "older"
    assert (repo / "bak_md/b.md").exists()


@pytest.mark.parametrize(
    "name", ["casmi_a", "kaggle1", "enveda_x", "../x", "A", "a b", ""]
)
def test_names_must_be_neutral(box, name):
    repo, _, _, env = box
    lst = listing(repo, "bak_md/b.md")
    assert run(env, "send", name, lst).returncode != 0
    assert (repo / "bak_md/b.md").exists()


@pytest.mark.parametrize(
    "path",
    [
        "../outside.md",
        "/etc/hostname",
        ".claude/settings.json",
        "tools/x.py",
        "oof/x.parquet",
        "jobq/x.sh",
        "bak_md/kaggle.json",
        "bak_md/missing.md",
        "bak_md/link.md",
        "bak_md/secret.md",
    ],
)
def test_live_secret_or_odd_paths_are_refused(box, path):
    repo, remote, _, env = box
    for d in (".claude", "tools", "oof", "jobq"):
        (repo / d).mkdir(exist_ok=True)
    for f in (
        ".claude/settings.json",
        "tools/x.py",
        "oof/x.parquet",
        "jobq/x.sh",
        "bak_md/kaggle.json",
    ):
        (repo / f).write_text("x")
    os.link(repo / "bak_md/b.md", repo / "bak_md/hard.md")
    (repo / "bak_md/link.md").symlink_to(repo / "bak_md/b.md")
    (repo / "bak_md/secret.md").write_text("KGAT" + "_0123456789abcdef\n")
    lst = listing(repo, "bak_md/a one.md", path)
    assert run(env, "send", "notes_a", lst).returncode != 0
    assert (repo / "bak_md/a one.md").exists()
    assert not (remote / "notes_a.tar").exists()


def test_the_real_server_path_cannot_be_redirected():
    env = {k: v for k, v in os.environ.items() if not k.startswith("OFF")}
    r = run(env, "where", OFFLOAD_REMOTE="/large/GROUP/aaa/s")
    assert r.returncode == 0
    assert r.stdout.strip() == "mdx-cpu:/large/GROUP/aaa/mm/offload"


@pytest.fixture
def data(box, tmp_path):
    repo, remote, fake, env = box
    root = tmp_path / "data"
    for d in ("work/dreams/train", "work/cv", "agentlab", "ext/kaggle"):
        (root / d).mkdir(parents=True)
    (root / "work/dreams/train/a.npy").write_bytes(b"x" * 5000)
    (root / "ext/kaggle/b.bin").write_bytes(bytes(range(256)) * 9)
    return repo, remote, root, dict(env, OFFLOAD_DATA=str(root))


def test_data_files_go_the_same_way_and_come_back(data):
    repo, remote, root, env = data
    lst = listing(repo, "work/dreams/train/a.npy", "ext/kaggle/b.bin")
    r = run(env, "send-data", "emb_a", lst)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (root / "work/dreams").exists()
    assert stat.S_IMODE((remote / "emb_a.tar").stat().st_mode) == 0o600
    r = run(env, "restore-data", "emb_a", "ext/kaggle/b.bin")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (root / "ext/kaggle/b.bin").read_bytes() == (bytes(range(256)) * 9)


@pytest.mark.parametrize(
    "path",
    [
        "agentlab/map.json",
        "work/cv/cv2.parquet",
        "work/fp/x/pred_A.npz",
        "work_p10k/x.npy",
        "data/train.parquet",
        "casmi_base/run/r1/work/submission.csv",
        "git/casmi.git/HEAD",
        "hf/token",
        "work/dreams/hard.npy",
    ],
)
def test_results_live_inputs_and_keys_stay(data, path):
    repo, remote, root, env = data
    f = root / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("x")
    os.link(f, root / "other_name")
    if not path.endswith("hard.npy"):
        (root / "other_name").unlink()
    lst = listing(repo, "ext/kaggle/b.bin", path)
    assert run(env, "send-data", "emb_a", lst).returncode != 0
    assert (root / "ext/kaggle/b.bin").exists()
    assert not (remote / "emb_a.tar").exists()


def test_run_directories_give_up_only_their_spectrum_caches(data):
    repo, _, root, env = data
    d = root / "casmi_base/run/ma_x/work/work"
    d.mkdir(parents=True)
    (d / "spec_mz.npy").write_text("cache")
    (d / "submission.csv").write_text("result")
    lst = listing(repo, "casmi_base/run/ma_x/work/work/spec_mz.npy")
    assert run(env, "send-data", "cache_a", lst).returncode == 0
    assert not (d / "spec_mz.npy").exists()
    assert (d / "submission.csv").exists()


@pytest.fixture
def image(box, tmp_path):
    repo, remote, fake, env = box
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/bash\n"
        f'echo "$*" >> {tmp_path}/docker.log\n'
        'case "$1" in\n'
        f"save) tar -C {tmp_path} -cf - repo/bak_md;;\n"
        "ps) cat " + str(tmp_path / "ps.txt") + ";;\n"
        "image) echo sha256:0123;;\n"
        "esac\n"
    )
    docker.chmod(0o755)
    (tmp_path / "ps.txt").write_text("")
    return tmp_path, remote, dict(env, OFFLOAD_DOCKER=str(docker))


def test_an_own_unused_image_is_saved_then_removed(image):
    tmp, remote, env = image
    r = run(env, "send-image", "img_a", "casmi-dreams:1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (remote / "img_a.tar").stat().st_size > 1000
    assert "image rm casmi-dreams:1" in (tmp / "docker.log").read_text()


@pytest.mark.parametrize(
    "name", ["ntl:cu128", "santa:py", "casmi:cu128", "casmi-gbox:1", "x"]
)
def test_other_images_are_refused(image, name):
    tmp, remote, env = image
    assert run(env, "send-image", "img_a", name).returncode != 0
    assert not (remote / "img_a.tar").exists()
    log = tmp / "docker.log"
    assert not log.exists() or "rm" not in log.read_text()


def test_an_image_in_use_is_kept(image):
    tmp, remote, env = image
    (tmp / "ps.txt").write_text("abc\n")
    assert run(env, "send-image", "img_a", "casmi-dreams:1").returncode != 0
    assert "image rm" not in (tmp / "docker.log").read_text()
