"""12-13 Task 2: put today's extd cell (two adducts added) in place of the old one in a built package, nothing else.
  python3 exp/2026-12-14/swap_extd.py DIR       refuses unless exactly one cell is the extd cell and only the adduct line differs"""
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, "tools")
import mknb  # noqa: E402

d = Path(sys.argv[1])
f = next(d.glob("*.ipynb"))
nb = json.loads(f.read_text())
new = mknb.post_cell("extd", {})
at = [i for i, c in enumerate(nb["cells"]) if "def load_ab(inp, windows)" in "".join(c["source"]) and c["cell_type"] == "code"]
assert len(at) == 1, at
old = "".join(nb["cells"][at[0]]["source"])
diff = [x for x in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0) if x[0] in "+-" and x[:3] not in ("+++", "---")]
print(diff)
assert len(diff) == 1 and diff[0].startswith('+    "[M-2H2O+H]+"'), "more than the adduct line differs"
nb["cells"][at[0]]["source"] = new.splitlines(keepends=True)
f.write_text(json.dumps(nb))
print("cell", at[0], "replaced;", f.stat().st_size, "bytes")
