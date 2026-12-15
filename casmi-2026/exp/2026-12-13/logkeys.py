"""12-13: the lines of a Kaggle log that matter before a submission.  python3 -I exp/2026-12-13/logkeys.py FILE.log"""
import json
import sys

t = open(sys.argv[1]).read()
try:
    r = json.loads(t)
except ValueError:
    r = [json.loads(x.strip().strip(",")) for x in t.splitlines() if x.strip().startswith("{")]
s = "".join(x["data"] for x in r)
print("last time", r[-1].get("time"))
for x in s.splitlines():
    if any(k in x for k in ("H-NET4", "post-processing", "Traceback", "Error", "neon17_cell", "Verified final")) and "Warning" not in x:
        print(x[:420])
