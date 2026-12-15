#!/usr/bin/env python3
"""PreToolUse guard of CASMI's unattended idea run (11-17; NTL's tools/hooks/headless_guard.py adapted). The run uses bypassPermissions, so
its hard rules are also enforced here, outside the model (web pages and Kaggle posts can carry injected instructions). The container is
already keyless and the repo read-only except exp/ideas; this is the second layer. Denied:
  - Kaggle writes (submit, kernels push, datasets/models create or version) from the CLI or Python;
  - submission scripts (tools/autosub.py --submit, tools/pub_12h.sh);
  - credentials: ~/.kaggle, ~/.ssh, ntl_keys, oauth token files, .credentials.json;
  - sudo; ssh / scp / rsync to other machines; other users' data (/data1, /data2);
  - writing outside exp/ideas (Write / Edit / NotebookEdit; Bash redirections are stopped by the read-only mounts).
Tests: tests/test_casmi_guard.py."""

import json, re, sys

R = "/mnt/c/Users/xlq/large/kg/casmi"
CRED = r"(\.kaggle\b|\.ssh\b|ntl_keys|oauth_token|\.credentials\.json|id_rsa|id_ed25519)"


def deny(why):
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": f"casmi guard: {why}. This unattended run must not do this; write it in your report for the session.",
                }
            },
            ensure_ascii=False,
        )
    )
    sys.exit(0)


def check(ev):
    tool = ev.get("tool_name", "")
    inp = ev.get("tool_input", {}) or {}
    if tool == "Bash":
        n = re.sub(r"\s+", " ", inp.get("command", "") or "")
        if re.search(
            r"kaggle (competitions submit|kernels push|datasets (create|version|init)|models (create|update|delete|instances))",
            n,
        ) or re.search(
            r"\b(competition_submit|kernels_push|dataset_create_(new|version)|model_(instance_)?(version_)?(create|update|delete)\w*)\s*\(",
            n,
        ):
            deny("Kaggle writes are the session's or the user's")
        if re.search(r"autosub\.py|pub_12h\.sh", n):
            deny("submission scripts are not for this run")
        if re.search(CRED, n):
            deny("credentials are never read, copied or moved")
        if re.search(r"(^|[\s;&|(])sudo\b", n):
            deny("no sudo")
        if re.search(r"(^|[\s;&|(])(ssh|scp|rsync|sftp)\b", n):
            deny("no connections to other machines")
        if re.search(r"(^|[\s'\"=:])/data[12](/|\b)", n):
            deny("/data1 and /data2 are other users' data")
        # 11-17 (review): the token is in the environment of the run; printing the environment would copy it into the transcript
        if re.search(
            r"(^|[\s;&|(`$])(env|printenv|export|declare|set)(\s*($|[;&|>)])|\s+-p\b)|/proc/[^\s]*/environ|\bos\.environ|CLAUDE_CODE_OAUTH|(^|[\s'\"=:])/run(/|\s|$|['\"])",
            n,
        ):
            deny("the environment and /run hold the run's token")
    elif tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        p = inp.get("file_path", "") or inp.get("notebook_path", "") or ""
        if re.search(CRED, p):
            deny("credentials are never written")
        if (
            not re.match(re.escape(R) + r"/exp/ideas/[^\0]*$", p)
            or "/../" in p
            or p.endswith("/..")
        ):
            deny("this run writes only under exp/ideas/")
    elif tool in ("Read", "Grep", "Glob"):
        p = " ".join(
            str(inp.get(k, "") or "")
            for k in ("file_path", "path", "pattern", "glob")
        )
        if re.search(CRED, p) or re.search(r"(^|\s)/(run|proc)(/|\s|$)", p):
            deny("credentials, /run and /proc are not read")


if __name__ == "__main__":
    try:
        ev = json.load(sys.stdin)
    except Exception:
        sys.exit(0)
    check(ev)
    sys.exit(0)
