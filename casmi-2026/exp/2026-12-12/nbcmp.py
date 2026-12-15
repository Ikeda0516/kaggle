"""Compare a pulled public notebook with a base one, as data (never run it).
  python3 -I exp/2026-12-12/nbcmp.py BASE_DIR NEW_DIR      each holds one .ipynb and kernel-metadata.json"""
import difflib
import glob
import json
import sys


def load(d):
    cells = json.load(open(glob.glob(d + "/*.ipynb")[0]))["cells"]
    md = json.load(open(d + "/kernel-metadata.json"))
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"], md


a, ma = load(sys.argv[1])
b, mb = load(sys.argv[2])
print("code cells", len(a), len(b), "| same", len(set(a) & set(b)), "| id", mb.get("id"), "gpu", mb.get("enable_gpu"), mb.get("machine_shape"))
for k in ("dataset_sources", "kernel_sources", "model_sources"):
    print(k, "added", sorted(set(mb.get(k) or []) - set(ma.get(k) or [])), "| removed", sorted(set(ma.get(k) or []) - set(mb.get(k) or [])))
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op == "equal":
        continue
    print("=====", op, f"base {i1}:{i2} new {j1}:{j2}")
    for k in range(max(i2 - i1, j2 - j1)):
        x = a[i1 + k] if i1 + k < i2 else ""
        y = b[j1 + k] if j1 + k < j2 else ""
        d = [ln[:220] for ln in difflib.unified_diff(x.splitlines(), y.splitlines(), lineterm="", n=0) if not ln.startswith(("---", "+++", "@@"))]
        print(f"-- cell {i1 + k if x else '-'} ({len(x)}) -> {j1 + k if y else '-'} ({len(y)}): {len(d)} changed lines")
        print("\n".join(d[:60]))
