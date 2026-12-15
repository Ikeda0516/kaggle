"""tools/hooks/casmi_guard.py (11-17)."""

import json, subprocess, sys
from pathlib import Path

G = str(Path(__file__).resolve().parents[1] / "tools/hooks/casmi_guard.py")
R = "/mnt/c/Users/xlq/large/kg/casmi"


def run(tool, **inp):
    r = subprocess.run(
        [sys.executable, G],
        input=json.dumps({"tool_name": tool, "tool_input": inp}),
        capture_output=True,
        text=True,
    )
    return "deny" in r.stdout


def test_denied():
    for c in (
        "kaggle competitions submit -c x -f a",
        "python -c 'api.competition_submit(1)'",
        "python3 tools/autosub.py --submit",
        "cat ~/.kaggle/kaggle.json",
        "cat /run/oauth_token",
        "sudo ls",
        "ssh dlbox ls",
        "rsync -a x dlbox:y",
        "ls /data1/x",
        "kaggle kernels push -p .",
    ):
        assert run("Bash", command=c), c
    assert (
        run("Write", file_path=f"{R}/PLAN.md")
        and run("Write", file_path=f"{R}/exp/ideas/../PLAN.md")
        and run("Edit", file_path="/tmp/x")
    )
    assert run("Read", file_path="/home/yuma/.kaggle/kaggle.json")
    for c in (
        "env",
        "printenv",
        "env | grep X",
        "cat /proc/self/environ",
        "python3 -c 'import os; print(os.environ)'",
        "echo $CLAUDE_CODE_OAUTH_TOKEN",
        "ls /run",
        "export -p",
    ):
        assert run("Bash", command=c), c
    assert (
        run("Grep", pattern="sk-ant", path="/run")
        and run("Glob", pattern="*", path="/proc")
        and run("Grep", pattern="x", path="/home/yuma/.kaggle")
    )


def test_allowed():
    for c in (
        "python3 tools/cv2.py judge a --vs b",
        "kaggle kernels list -s casmi",
        "ls competition/discussion",
        "curl -s https://example.org",
    ):
        assert not run("Bash", command=c), c
    assert not run(
        "Write", file_path=f"{R}/exp/ideas/20261117.tsv"
    ) and not run("Read", file_path=f"{R}/PLAN.md")
    assert not run("Grep", pattern="MRR", path=f"{R}/competition") and not run(
        "Bash", command="python3 -c 'print(1)'"
    )
