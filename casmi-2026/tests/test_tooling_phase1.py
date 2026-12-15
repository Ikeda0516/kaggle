"""Phase 1 of H-TOOLING: git, uv, Ruff, Makefile (PLAN.md 11-29)."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import format_check  # noqa: E402  (the repository is not a package)

IGNORED = [
    "logs/x.log",
    "oof/x.parquet",
    "oof/x.json",
    "oof/auto_submissions.csv",
    "jobq/backlog.tsv",
    "competition/overview.md",
    "past_comp/a/SUMMARY.md",
    "bak_md/PLAN_1.md",
    "exp/ideas/1/code/a/run.py",
    "research/auto/x.md",
    "exp/day1/x.parquet",
    "exp/day1/x.npz",
    "exp/day1/x.pt",
    "exp/day1/x.pkl",
    "exp/day1/x.duckdb",
    "exp/day1/x.duckdb.wal",
    "mlruns/0/meta.yaml",
    "outputs/a/b.log",
    "multirun/a/b.yaml",
    ".ruff_cache/x",
    ".pytest_cache/x",
    ".venv/bin/python",
    "tools/__pycache__/x.pyc",
    ".claude/settings.json",
    ".claude/settings.local.json",
    "kaggle.json",
    ".env",
    "a/secret.pem",
]
TRACKED = [
    "tools/x.py",
    "tools/x.sh",
    "tests/test_x.py",
    "exp/2026-11-29/x.py",
    "exp/2026-11-29/x.sh",
    "docs/x.md",
    "conf/config.yaml",
    "src/casmi/x.py",
    "docker/casmi/Dockerfile",
    "oof/autojudge.tsv",
    "oof/agentlab.tsv",
    "CLAUDE.md",
    "PLAN.md",
    "Makefile",
    "pyproject.toml",
    "uv.lock",
    ".claude/skills/pub/SKILL.md",
]


@pytest.fixture(scope="module")
def ignorer(tmp_path_factory):
    d = tmp_path_factory.mktemp("repo")
    env = dict(os.environ, HOME=str(d), GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", "init", "-q", str(d)], check=True, env=env)
    (d / ".gitignore").write_text((REPO / ".gitignore").read_text())

    def ignored(path):
        cmd = ["git", "-C", str(d), "check-ignore", "-q", "--no-index", path]
        return subprocess.run(cmd, env=env).returncode == 0

    return ignored


@pytest.mark.parametrize("path", IGNORED)
def test_gitignore_keeps_out(ignorer, path):
    assert ignorer(path)


@pytest.mark.parametrize("path", TRACKED)
def test_gitignore_lets_in(ignorer, path):
    assert not ignorer(path)


def test_the_git_directory_is_hidden_from_the_research_container():
    env = dict(os.environ, DOCK_DRY="1")
    r = subprocess.run(
        ["bash", "tools/dock.sh", "agent", "casmi-agent-20260101_0100", "x"],
        capture_output=True,
        text=True,
        cwd=REPO,
        env=env,
    )
    assert r.returncode == 0 and "casmi-agent-net" in r.stdout
    mounts = [x for x in r.stdout.split() if x.startswith("/home/yuma/kg")]
    assert not mounts and "/home/yuma/kg/casmi" not in r.stdout
    pointer = REPO / ".git"
    if pointer.exists():
        assert pointer.is_file() and not pointer.is_symlink()
        where = pointer.read_text().split("gitdir:", 1)[1].strip()
        assert where == "/home/yuma/kg/casmi/git/casmi.git"


def test_pyproject_holds_pep8():
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text())
    ruff = cfg["tool"]["ruff"]
    assert ruff["line-length"] == 79
    assert ruff["target-version"] == "py310"
    assert set(ruff["lint"]["select"]) == {"E", "W", "N", "F", "I"}
    assert ruff["lint"]["pycodestyle"]["max-doc-length"] == 72
    assert not ruff["lint"].get("ignore")
    for skipped in (
        "*.ipynb",
        "exp/ideas",
        "research/agentpack_sample",
        "competition",
    ):
        assert skipped in ruff["extend-exclude"]
    assert cfg["project"]["requires-python"] == "==3.13.*"
    assert cfg["tool"]["uv"]["package"] is False
    for pkg in cfg["dependency-groups"]["tools"]:
        assert "==" in pkg
    assert cfg["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]


def test_the_migration_list_only_names_old_files():
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text())
    left = cfg["tool"]["ruff"]["lint"]["per-file-ignores"]
    for name, codes in left.items():
        assert (REPO / name).is_file() and "*" not in name
        assert codes and not name.startswith("src/")
    for new in (
        "tools/vdfree.py",
        "tools/format_check.py",
        "tests/test_data_utils.py",
        "tests/test_hydra_mlflow.py",
        "tests/test_offload_mm.py",
        "tests/test_tooling_phase1.py",
        "tests/test_vdfree.py",
    ):
        assert new not in left


A = 'def f(x):\n    """Doc.\n\n    more\n    """\n    return x+1;\n'


@pytest.mark.parametrize(
    "new",
    [
        'def f(x):\n    """Doc.\n\n    more\n    """\n    return x + 1\n',
        'def f(x):\n  """Doc.\n\n  more\n  """\n  return (x + 1)\n',
    ],
)
def test_format_check_accepts_the_same_code(new):
    assert format_check.same(A, new)


@pytest.mark.parametrize(
    "new",
    [
        A.replace("x+1", "x+2"),
        A.replace("Doc.", "Other."),
        A.replace("def f", "def g"),
        A + "import os\n",
        A.replace("return", "return -"),
    ],
)
def test_format_check_refuses_other_code(new):
    assert not format_check.same(A, new)


def test_format_check_compares_strings_exactly():
    a = "X = '''a\n  b'''\n"
    assert not format_check.same(a, "X = '''a\nb'''\n")


def test_format_check_replaces_files_one_by_one(tmp_path):
    live, new = tmp_path / "live", tmp_path / "new"
    for d in (live, new):
        (d / "tools").mkdir(parents=True)
    (live / "tools/a.py").write_text("x=1\n")
    (new / "tools/a.py").write_text("x = 1\n")
    (live / "tools/b.py").write_text("y=1\n")
    (new / "tools/b.py").write_text("y = 2\n")
    bad = format_check.install(new, live, ["tools/a.py", "tools/b.py"])
    assert bad == ["tools/b.py"]
    assert (live / "tools/a.py").read_text() == "x=1\n"
    ok = format_check.install(new, live, ["tools/a.py"])
    assert ok == [] and (live / "tools/a.py").read_text() == "x = 1\n"


def test_format_check_skips_a_file_edited_meanwhile(tmp_path):
    live, new = tmp_path / "live", tmp_path / "new"
    live.mkdir(), new.mkdir()
    (new / "a.py").write_text("x = 1\n")
    (live / "a.py").write_text("x=1\nz=3\n")
    assert format_check.install(new, live, ["a.py"]) == ["a.py"]


def make(*args):
    return subprocess.run(
        ["make", "-n", *args], capture_output=True, text=True, cwd=REPO
    )


needs_make = pytest.mark.skipif(
    subprocess.run(
        ["sh", "-c", "command -v make"], capture_output=True
    ).returncode
    != 0,
    reason="make is not in this image",
)


@needs_make
@pytest.mark.parametrize(
    "target, wanted",
    [
        ("lint", "tools/dock.sh run ruff check"),
        ("test", "tools/dock.sh run python -m pytest"),
        ("guard", "bash tools/guard.sh"),
        ("status", "bash tools/session_status.sh"),
        ("format", "tools/dock.sh run ruff format"),
        ("offload-list", "bash tools/offload_mm.sh list"),
        ("tmux-status", "bash tools/tmux_status.sh"),
    ],
)
def test_make_targets(target, wanted):
    r = make(target)
    assert r.returncode == 0 and wanted in r.stdout, r.stderr


def test_makefile_runs_python_only_through_dock():
    text = (REPO / "Makefile").read_text()
    for line in text.splitlines():
        if line.startswith("\t") and "python" in line:
            assert "tools/dock.sh run" in line or "$(DOCK)" in line


def test_tmux_status_only_reads():
    text = (REPO / "tools/tmux_status.sh").read_text()
    for word in ("kill", "new-session", "rm ", "mv ", "sudo", "send-keys"):
        assert word not in text
