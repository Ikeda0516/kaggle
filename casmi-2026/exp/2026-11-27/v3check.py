#!/usr/bin/env python3
"""11-27 Trust CV v3, the condition to trust it (PLAN.md, registered 20:27): on one finished chain run of a CV set, apply the four post-
processing cells whose Public outcome is known, exactly as submitted (tools/mknb.py post_cell; H-STACK weights stack505_w.json unchanged):
    npblock (Public -0.046), nplast (-0.091), stack (-0.089), stacknovel (-0.072)       (all four went DOWN on Public by 7-15 molecules)
and score each against the CV answers, paired with the chain itself (molecule bootstrap SE). v3 is trusted only if its numbers point the
same way as Public for all four (<= 0).
usage: v3check.py SET TAG [POSTS]      SET cv2a|cv2b|np3|np2b2f, TAG = the chain (505, 505lf, 509, 509lf ...), POSTS comma list (default all 4)
inputs (work/chain): sub_<TAG>_<SET>.csv, ev/w<TAG>_<SET>/{neural_ours,neural_public}.parquet, ev/var_<TAG>_<SET>/ (fetch_ev.sh), ans_<SET>.parquet
output: oof/v3check_<TAG>_<SET>.parquet (molecule_id, set, rr_chain, rr_<post>...) and lines "V3 <TAG> <SET> <post> <set> ..." on stdout.
Caveat (printed): the H-STACK weights were fitted on cv2a+cv2b molecules (with the leaky chain's evidence), so on cv2a/cv2b the stack rows are
in-sample (biased upwards); np3 and np2b2f are out of sample.
Tests: tests/test_v3check.py"""

import os, shutil, sys, tempfile
import numpy as np, pandas as pd

REPO = "/mnt/c/Users/xlq/large/kg/casmi"
C = os.environ.get("CASMI_CHAIN", "/home/yuma/kg/casmi/work/chain")
POSTS = ("npblock", "nplast", "stack", "stacknovel")
PUBLIC = {
    "npblock": -0.046,
    "nplast": -0.091,
    "stack": -0.089,
    "stacknovel": -0.072,
}
W_V1 = {
    "A1": 0.20,
    "A2": 0.45,
    "C3": 0.35,
}  # Trust CV v1's prior on the three groups (cv2 sets only)


def rr_of(sub_path, ans, ik14):
    """molecule_id -> reciprocal rank of the answer key in the first 25 (0 when absent); molecules not in ans are ignored"""
    s = pd.read_csv(sub_path)
    out = {}
    for m, v in zip(s.iloc[:, 0].astype(str), s.iloc[:, 1].fillna("")):
        if m not in ans:
            continue
        k = [ik14(t) for t in str(v).split(";")[:25] if t.strip()]
        out[m] = 1.0 / (k.index(ans[m]) + 1) if ans[m] in k else 0.0
    return pd.Series(out, dtype=float)


def paired(x, rng, n=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return 0.0, 0.0
    return float(x.mean()), float(
        np.std([rng.choice(x, len(x)).mean() for _ in range(n)])
    )


def weighted(t, col, rng, n=2000):
    """Trust CV v1's weighted main number on cv2 sets (A1 .20, A2 .45, C3 .35): the paired difference and its bootstrap SE (within-group resampling)"""
    g = {
        k: (t[t.set == k][col] - t[t.set == k].rr_chain).to_numpy()
        for k in W_V1
        if (t.set == k).any()
    }
    if len(g) != len(W_V1):
        return None
    m = sum(W_V1[k] * g[k].mean() for k in g)
    bs = [
        sum(W_V1[k] * rng.choice(g[k], len(g[k])).mean() for k in g)
        for _ in range(n)
    ]
    return float(m), float(np.std(bs))


def stage(W, S, TAG, post):
    """a fresh copy of the chain's files in W laid out as the cell expects (/kaggle/working -> W, /kaggle/input -> W/input)"""
    os.makedirs(f"{W}/input/w")
    shutil.copy(f"{C}/sub_{TAG}_{S}.csv", f"{W}/submission.csv")
    if post in ("stack", "stacknovel"):
        for f in ("neural_ours.parquet", "neural_public.parquet"):
            shutil.copy(f"{C}/ev/w{TAG}_{S}/{f}", W)
        shutil.copytree(f"{C}/ev/var_{TAG}_{S}", f"{W}/variants")
        shutil.copy(
            os.environ.get(
                "STACK_W", "/home/yuma/kg/casmi/work/stack505/stack505_w.json"
            ),
            f"{W}/input/w/stack505_w.json",
        )  # 11-28: STACK_W = other weights (H-STACK-LF)
    if post == "stacknovel":
        from rdkit import Chem

        a = pd.read_parquet(
            f"{C}/ans_{'np2b2' if S.startswith('np2b2') else S}.parquet"
        )

        def raw14(s):
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            return Chem.MolToInchiKey(m)[:14] if m else None

        tr = pd.read_parquet(
            "/home/yuma/kg/casmi/data/train.parquet",
            columns=["ingest_lib", "inchikey14"],
        )
        if S in (
            "cv2a",
            "cv2b",
        ):  # the CV's own train: without np-examples and the A2/C3 answers
            rm = {
                raw14(s)
                for s, st in zip(a.smiles, a.set)
                if st in ("A2", "C3")
            }
            tr = tr[
                (tr.ingest_lib != "enveda-np-examples")
                & ~tr.inchikey14.isin(rm)
            ]
        os.makedirs(f"{W}/input/comp")
        tr.drop_duplicates("inchikey14").to_parquet(
            f"{W}/input/comp/train.parquet"
        )
    if post in ("npblock", "nplast"):
        os.makedirs(f"{W}/input/casmi-np-keys")
        shutil.copy(
            "/home/yuma/kg/casmi/work/kds/casmi-np-keys/np_keys.parquet",
            f"{W}/input/casmi-np-keys/",
        )


def run_post(W, post):
    sys.path.insert(0, f"{REPO}/tools")
    import mknb as M

    code = (
        M.post_cell(post, {})
        .replace("/kaggle/working", W)
        .replace("/kaggle/input", f"{W}/input")
    )
    exec(compile(code, f"cell_{post}", "exec"), {})
    return os.path.exists(
        f"{W}/submission_before_post.csv"
    )  # False = the cell skipped itself (an error inside): reported, not hidden


def main(argv):
    S, TAG = argv[0], argv[1]
    posts = argv[2].split(",") if len(argv) > 2 else list(POSTS)
    assert all(p in POSTS for p in posts), posts
    sys.path.insert(0, f"{REPO}/tools")
    import metric as ME

    a = pd.read_parquet(
        f"{C}/ans_{'np2b2' if S.startswith('np2b2') else S}.parquet"
    )
    ans = dict(zip(a.molecule_id.astype(str), a.ik14c))
    t = pd.DataFrame(
        dict(rr_chain=rr_of(f"{C}/sub_{TAG}_{S}.csv", ans, ME.ik14))
    )
    for post in posts:
        W = tempfile.mkdtemp(
            prefix=f"v3_{post}_", dir=os.environ.get("TMPDIR", "/tmp")
        )
        try:
            stage(W, S, TAG, post)
            ok = run_post(W, post)
            t[f"rr_{post}"] = rr_of(
                f"{W}/submission.csv", ans, ME.ik14
            ).reindex(t.index)
            if not ok:
                print(
                    f"V3 {TAG} {S} {post} SKIPPED by the cell (an error inside; the list is the chain's)"
                )
        finally:
            shutil.rmtree(W, ignore_errors=True)
    t["set"] = a.set_index(a.molecule_id.astype(str)).set.reindex(t.index)
    t.index.name = "molecule_id"
    sfx = (
        ("_" + os.path.basename(os.environ["STACK_W"]).split(".")[0])
        if os.environ.get("STACK_W")
        else ""
    )  # 11-28: other weights -> another file
    t.reset_index().to_parquet(
        f"{REPO}/oof/v3check_{TAG}_{S}{sfx}.parquet", index=False
    )
    rng = np.random.default_rng(0)
    for post in posts:
        c = f"rr_{post}"
        for st, g in [("ALL", t)] + list(t.groupby("set")):
            x = g[c] - g.rr_chain
            m, se = paired(x, rng)
            print(
                f"V3 {TAG} {S} {post:10s} {st:4s} n {len(g):3d} chain {g.rr_chain.mean():.4f} post {g[c].mean():.4f} d {m:+.4f} se {se:.4f} up {(x > 0).sum()} dn {(x < 0).sum()}"
            )
        w = weighted(t, c, rng)
        if w:
            print(
                f"V3 {TAG} {S} {post:10s} WV1  d {w[0]:+.4f} se {w[1]:.4f}   (Public {PUBLIC[post]:+.3f})"
            )
    if S in ("cv2a", "cv2b") and any(p.startswith("stack") for p in posts):
        print(
            "V3 note: the stack weights were fitted on cv2a+cv2b molecules -> the stack rows of cv2a/cv2b are in-sample (biased upwards)"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
