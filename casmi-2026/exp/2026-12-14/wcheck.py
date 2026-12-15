"""12-14: the molecule weights of medal_mc2.load (the simulations) against allnb_hold.weights (the box MRR): per group the share, the number of molecules and the weight."""
import json, sys
from collections import Counter, defaultdict
import numpy as np
sys.path[:0] = ["exp/2026-12-12", "exp/2026-12-14"]
import medal_mc2 as M
b, ev, w = M.load()
n, s, sh = Counter(), defaultdict(float), {}
for x, v in zip(b, w):
    k = (x["set"], str(x["grp"])); n[k] += 1; s[k] += v; sh[k] = x["share"]
for k in n: print(k, "n", n[k], "share", round(sh[k], 4), "sum w", round(s[k], 4), "per molecule", round(s[k] / n[k], 5))
print([ (x["set"], x["mol"], x["grp"], x["share"]) for x in b if x["mol"] in ("m_0c2894", "m_2f9d27")])
