"""Fill the key cache with the chain lists and the answers (H-ALLNB)."""
import sys, time
from pathlib import Path
from casmi import allnb
if __name__ == "__main__":
    r = allnb.Runner("/var/tmp/casmi_base/allnb", "/var/tmp/casmi_base", Path.home() / "kg/casmi/work/chain", "oof", "0")
    for s in ("np2b2f", "np3", "nk2f", "nkf"):
        t = time.time()
        a = r.answers(s); b = r.base_lists(s, a)
        print(s, len(a), len(b), round(time.time() - t), flush=True)
