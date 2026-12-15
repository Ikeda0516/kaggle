"""exp/2026-11-29/set_pipeline.sh: the second try when a GPU stage of the chain ran out of its time budget (11-30)."""

import pathlib
import subprocess

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "exp/2026-11-29/set_pipeline.sh"


def run(tmp, fail, log):
    """Run the script's lane() with a stand-in chain that fails `fail` times and leaves `log`."""
    text = SRC.read_text()
    a = text.index("lane() {")
    func = text[a : text.index("\n}\n", a) + 3]
    chain = tmp / "chain.sh"
    chain.write_text(
        f'echo run >> {tmp}/count\nn=$(wc -l < {tmp}/count)\nmkdir -p {tmp}/ma {tmp}/run/ma_$3_$1/work\n'
        f"[ $n -gt {fail} ] && {{ touch {tmp}/ma/sub_$3_base_$1.csv; exit 0; }}\n"
        f"printf '%s\\n' '{log}' > {tmp}/run/ma_$3_$1/work/submission_pipeline.log; exit 3\n"
    )
    p = subprocess.run(
        ["bash", "-c", f"set -u; C={tmp}; R={tmp}/run\n{func}\nlane {chain} b1n6f arms.tsv ma509; echo after"],
        capture_output=True, text=True, timeout=30,
    )
    assert p.returncode == 0 and "after" in p.stdout, p.stderr
    return len((tmp / "count").read_text().splitlines()), p.stdout


BUDGET = 'ICE meta {"status": "budget", "n_mols": 494}'


@pytest.mark.parametrize(
    ("fail", "log", "runs"),
    [
        (0, BUDGET, 1),  # it worked: one run
        (1, BUDGET, 2),  # out of time once: one more
        (9, BUDGET, 2),  # never more than two
        (1, "AssertionError: Engine 2 did not cover all active molecules", 1),  # another reason: no second try
        (1, 'GL meta {"status": "ok"}', 1),
    ],
)
def test_second_try(tmp_path, fail, log, runs):
    """Only a budget failure is tried again, once."""
    n, out = run(tmp_path, fail, log)
    assert n == runs
    assert ("once more" in out) == (runs == 2)


def test_an_old_log_does_not_count(tmp_path):
    """A finished set with an old budget log is not run again."""
    (tmp_path / "run/ma_ma509_b1n6f/work").mkdir(parents=True)
    (tmp_path / "run/ma_ma509_b1n6f/work/submission_pipeline.log").write_text(BUDGET)
    n, _ = run(tmp_path, 0, BUDGET)
    assert n == 1


def test_every_chain_run_goes_through_lane():
    """The three chain runs of the script use lane(), and the script parses."""
    body = SRC.read_text()
    assert body.count("\nlane ") + body.count("; lane ") == 3
    assert subprocess.run(["bash", "-n", str(SRC)], check=False).returncode == 0
