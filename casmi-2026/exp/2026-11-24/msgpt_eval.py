#!/usr/bin/env python3
"""11-24 H-MSGPT (PLAN.md) judge: MS-GPT standalone hit@1/@10 and the registered combination (chain 0.492's ranks 21-25 replaced by MS-GPT's
top-5 not already in the chain by key; k=1 / k=10 recorded only) vs the chain, per molecule, on np2b2 (N2+N3) + C3 of cv2a and cv2b.
ranked.jsonl is untrusted data: read as JSON only. Usage: msgpt_eval.py SRC (chain|oracle)"""

import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/mnt/c/Users/xlq/large/kg/casmi/tools")
import metric as M, cvtest as CV

C = "/home/yuma/kg/casmi/work/chain"
R = "/home/yuma/kg/casmi/ext/msgpt/out"
SRC = sys.argv[1] if len(sys.argv) > 1 else "chain"
rng = np.random.default_rng(0)


def ik(s):
    try:
        return M.ik14(s) if s and len(s) < 2000 else None
    except Exception:
        return None


def msgpt(name):
    out = {}
    with open(f"{R}/res_{name}_{SRC}/ranked.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[str(r["identifier"])] = [
                str(c.get("smiles", "")) for c in r.get("candidates", [])
            ][:50]
    return out


def chain(sub):
    s = pd.read_csv(sub)
    return {
        m: str(v).split(";")[:25]
        for m, v in zip(s[s.columns[0]], s[s.columns[1]].fillna(""))
    }


def rr(lst, k):
    for i, x in enumerate(lst):
        if ik(x) == k:
            return 1.0 / (i + 1)
    return 0.0


def combine(ch, mg, k):
    have = {ik(x) for x in ch}
    new = []
    for x in mg:
        y = ik(x)
        if y and y not in have:
            new.append(x)
            have.add(y)
        if len(new) == k:
            break
    return ch[: 25 - len(new)] + new if new else ch


rows = []
for cv, name, sub, ans in [
    ("np2b2", "np2b2", "sub_492_np2b.csv", "ans_np2b2.parquet"),
    ("cv2a", "c3", "sub_492_cv2a.csv", "ans_cv2a.parquet"),
    ("cv2b", "c3", "sub_492_cv2b.csv", "ans_cv2b.parquet"),
]:
    a = pd.read_parquet(f"{C}/{ans}")
    if name == "c3":
        a = a[a.set == "C3"]
    ch = chain(f"{C}/{sub}")
    mg = msgpt(name)
    for m, st, smi in zip(a.molecule_id, a.set, a.smiles):
        k = ik(smi)
        c = ch.get(m, [])
        g = mg.get(str(m), [])
        gk = [ik(x) for x in g]
        rows.append(
            dict(
                cv=cv,
                molecule_id=m,
                set=st,
                has=bool(g),
                hit1=bool(gk[:1] == [k]),
                hit10=k in gk[:10],
                base=rr(c, k),
                in_chain=rr(c, k) > 0,
                **{f"k{n}": rr(combine(c, g, n), k) for n in (1, 5, 10)},
            )
        )
d = pd.DataFrame(rows)
os.makedirs("oof", exist_ok=True)
d.to_parquet(f"oof/msgpt_{SRC}.parquet", index=False)


def bs(x):
    x = np.asarray(x)
    return x.mean(), np.std(
        [rng.choice(x, len(x)).mean() for _ in range(2000)]
    )


print("SRC", SRC)
u = d.drop_duplicates("molecule_id")
for st, g in u.groupby("set"):
    h = g[g.has]
    print(
        f"{st} n{len(g)} with MS-GPT {len(h)} | hit@1 {h.hit1.mean():.3f} hit@10 {h.hit10.mean():.3f} | chain hit@25 {g.in_chain.mean():.3f}"
        f" | MS-GPT@10 hits the chain misses {(h.hit10 & ~h.in_chain).sum()}"
    )
for n in (1, 5, 10):
    x = d[f"k{n}"] - d.base
    s = "main" if n == 5 else "record"
    print(
        f"k={n} ({s}) all n{len(d)} mu {bs(x)[0]:+.4f} se {bs(x)[1]:.4f} up {(x > 0).sum()} down {(x < 0).sum()}",
        " | ".join(
            f"{st} {bs(g)[0]:+.4f}±{bs(g)[1]:.4f}"
            for st, g in x.groupby(d.set)
        ),
    )
