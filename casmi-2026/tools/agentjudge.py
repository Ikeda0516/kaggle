#!/usr/bin/env python3
"""11-27 H-AUTOLAB (PLAN.md): judge the finished agent experiments with rules fixed BEFORE any result (PLAN.md 登録 H-AUTOLAB, rules as
revised after the 11-27 review). Inputs are the strict TSVs made inside the post box on DL-BoxII (tools/agentpost.py via tools/agentrun.sh),
copied by tools/casmi_feed.py into $AGENTLAB_HOME/out/<name>/ (data first, then MANIFEST and rc). No parquet, JSON or SMILES of the
experiment is parsed here: every line must match a strict pattern (ids, InChIKey-14s, numbers); MANIFEST sha256s must match first.
- rerank_keys.tsv (molecule_id, set, KEY;KEY;...): on each EVAL set, the experiment's list replaces the 0.505 chain's list for the
  molecules it covers; reciprocal rank vs the hidden answers; paired difference to the chain, molecule bootstrap SE (2000).
  verdict "candidate" when pooled > 2 SE and no set below -2 SE (provisional while Trust CV v3 is not trusted; confirm on a fresh set).
- cvweights.tsv (molecule_id, set, w): weighted CV difference of the four changes with known Public outcome (oof/v3check_505_<set>.parquet:
  npblock -0.046, nplast -0.091, stack -0.089, stacknovel -0.072). verdict "candidate" when for ALL four the weighted value is closer to
  Public than the uniform one AND at least 3 of the 4 are negative (11-27 23:35: shrinkage toward 0 alone does not pass); the share of
  weight on molecules that no change moves is reported (weight_on_unmoved).
Results: $AGENTLAB_HOME/judged/<name>.json and oof/agentlab.tsv (exact; the research run cannot read them), research/agentlab_summary.tsv and
one line in logs/ALERT (what the research run CAN read: the verdict and differences rounded to 0.01, and only for experiments that changed
>= 50 molecules of every eval set -- review fix 11-27: exact per-set numbers would let it probe answers molecule by molecule).
11-27 (review fix): the pack's molecule ids are opaque (exp/2026-11-27/agentpack.py); $AGENTLAB_HOME/idmap.parquet maps them back here. Only
files listed in MANIFEST are judged, from the very bytes whose sha256 was checked. A judgement that crashed or hung (a .started marker
older than 2 h) becomes an error verdict; one experiment's error never stops the others.
usage: agentjudge.py [--name NAME]        Tests: tests/test_agentjudge.py"""

import argparse, hashlib, json, os, re, stat, sys, time
from pathlib import Path
import numpy as np, pandas as pd

R = Path(os.environ.get("AGENTLAB_ROOT", Path(__file__).resolve().parents[1]))
H = Path(os.environ.get("AGENTLAB_HOME", "/home/yuma/kg/casmi/agentlab"))
CHAIN = Path(os.environ.get("CASMI_CHAIN", "/home/yuma/kg/casmi/work/chain"))
PACK = Path(
    os.environ.get("AGENTPACK_OUT", "/home/yuma/kg/casmi/work/agentpack")
)
ANS = {
    "cv2a": "cv2a",
    "cv2b": "cv2b",
    "np3": "np3",
    "np2b2f": "np2b2",
    "nk": "nk",
    "nkf": "nkf",
    "nk2f": "nk2f",
    "b1nf": "b1nf",
    "b1n": "b1n",
    "cv2a_lf3": "cv2a",
    "cv2b_lf3": "cv2b",
}
SUB = {
    "cv2a_lf3": "sub_505lf3_cv2a.csv",
    "cv2b_lf3": "sub_505lf3_cv2b.csv",
}  # 11-28: the chain list of a pack set from another run
PUBLIC = {
    "npblock": -0.046,
    "nplast": -0.091,
    "stack": -0.089,
    "stacknovel": -0.072,
}
NAME = re.compile(r"^a[0-9]{6}_[a-z0-9_]{3,30}$")
ID = r"[A-Za-z0-9_]{1,40}"
K = r"(?:[A-Z]{14}|-)"
RERANK = re.compile(rf"^({ID})\t({ID})\t({K}(?:;{K}){{0,24}})$")
WEIGHT = re.compile(rf"^({ID})\t({ID})\t([0-9.eE+-]{{1,20}})$")
NUM = r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
NOTE = re.compile(rf"^([a-z0-9_.]{{1,60}})\t({NUM})$")
MAN = re.compile(r"^([0-9a-f]{64})  ([A-Za-z0-9_.]{1,40})$")
WEIGHT = re.compile(rf"^({ID})\t({ID})\t({NUM})$")
MIN_COVER = 50
MAX_LINES = 200_000


def plain(p, cap=50 << 20):
    try:
        st = os.lstat(p)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size <= cap


def lines(data, pat):
    out = []
    for i, l in enumerate(data.decode("ascii", "replace").split("\n")):
        if i >= MAX_LINES:
            break
        m = pat.match(l)
        if m:
            out.append(m.groups())
    return out


def verified(d):
    """-> ({file name: bytes} of the TSVs listed in MANIFEST whose sha256 matches, pack sets.json matched) or (None, False) while any differs"""
    if not plain(d / "MANIFEST", 1 << 16):
        return None, False
    files, pack_ok = {}, False
    for h, n in lines((d / "MANIFEST").read_bytes(), MAN):
        if n == "PACK_SETS_JSON":
            pack_ok = (
                plain(PACK / "sets.json")
                and hashlib.sha256(
                    (PACK / "sets.json").read_bytes()
                ).hexdigest()
                == h
            )
            continue
        if not n.endswith(".tsv") or not plain(d / n):
            return None, False
        b = (d / n).read_bytes()
        if hashlib.sha256(b).hexdigest() != h:
            return None, False
        files[n] = b
    return files, pack_ok


def idmap():
    m = pd.read_parquet(H / "idmap.parquet")
    return {
        (s, q): r for s, q, r in zip(m.set, m.opaque_id, m.real_id.astype(str))
    }


def bs(x, rng, n=2000):
    x = np.asarray(x, float)
    return (
        (
            float(x.mean()),
            float(np.std([rng.choice(x, len(x)).mean() for _ in range(n)])),
        )
        if len(x)
        else (0.0, 0.0)
    )


def judge_rerank(data, rng):
    sets = json.load(open(PACK / "sets.json"))["eval_sets"]
    ex = {}
    mp = idmap()
    for q, S, ks in lines(data, RERANK):
        if S in sets and (S, q) in mp:
            ex.setdefault(S, {})[mp[(S, q)]] = ks.split(";")
    out, allx, all0, allk = {}, [], [], []
    for S in sets:
        c = pd.read_parquet(
            PACK / f"sets/{S}/candidates.parquet",
            columns=["molecule_id", "smiles", "metric_key", "final_rank"],
        )
        key = dict(zip(c.smiles, c.metric_key))
        # 11-28 (EXP-118): drop0 = the chain's scored candidates in the pack's order (final rank, unranked after) = the chain without the
        # candidates it added after scoring, which no experiment can see; exp - drop0 is the model's own effect
        c["real"] = [mp.get((S, q)) for q in c.molecule_id.astype(str)]
        c["_fr"] = c.final_rank.fillna(np.inf)
        d0 = {
            r: g.sort_values("_fr", kind="stable").metric_key.tolist()[:25]
            for r, g in c[c.real.notna()].groupby("real", sort=False)
        }
        a = pd.read_parquet(CHAIN / f"ans_{ANS[S]}.parquet")
        ans = dict(zip(a.molecule_id.astype(str), a.ik14c))
        grp = dict(zip(a.molecule_id.astype(str), a.set))
        sub = pd.read_csv(CHAIN / SUB.get(S, f"sub_505_{S}.csv"))
        rows = []
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles.fillna("")):
            if m not in ans:
                continue
            ch = [key.get(s.strip()) for s in str(v).split(";") if s.strip()][
                :25
            ]
            e = ex.get(S, {}).get(m, ch)
            rr = lambda L: 1.0 / (L.index(ans[m]) + 1) if ans[m] in L else 0.0
            sc = set(d0.get(m, []))
            it = iter([k for k in e if k in sc])
            kp = [
                x if x not in sc else next(it, None) for x in ch
            ]  # keep mode
            rows.append(
                (
                    grp.get(m),
                    rr(ch),
                    rr(e),
                    m in ex.get(S, {}),
                    rr(d0.get(m, ch)),
                    rr(kp),
                )
            )
        t = pd.DataFrame(
            rows, columns=["g", "chain", "exp", "covered", "drop0", "keep"]
        )
        d = (t.exp - t.chain).values
        mu, se = bs(d, rng)
        allx.append(d)
        d3 = (t.keep - t.chain).values
        mu3, se3 = bs(d3, rng)
        allk.append(d3)
        d2 = (t.exp - t.drop0).values
        mu2, se2 = bs(d2, rng)
        all0.append(d2)
        out[S] = dict(
            n=len(t),
            covered=int(t.covered.sum()),
            chain=round(float(t.chain.mean()), 4),
            exp=round(float(t.exp.mean()), 4),
            d=round(mu, 4),
            se=round(se, 4),
            up=int((d > 0).sum()),
            dn=int((d < 0).sum()),
            groups={
                str(g): round(float((x.exp - x.chain).mean()), 4)
                for g, x in t.groupby("g")
            },
            drop0=round(float(t.drop0.mean()), 4),
            d_vs_drop0=round(mu2, 4),
            se_vs_drop0=round(se2, 4),
            up_vs_drop0=int((d2 > 0).sum()),
            dn_vs_drop0=int((d2 < 0).sum()),
            keep=round(float(t.keep.mean()), 4),
            d_keep=round(mu3, 4),
            se_keep=round(se3, 4),
            up_keep=int((d3 > 0).sum()),
            dn_keep=int((d3 < 0).sum()),
        )
    mu, se = bs(np.concatenate(allx), rng) if allx else (0.0, 0.0)
    mu2, se2 = bs(np.concatenate(all0), rng) if all0 else (0.0, 0.0)
    ok = mu > 2 * se and all(v["d"] > -2 * v["se"] for v in out.values())
    own = mu2 > 2 * se2
    verdict = (
        (
            "candidate (provisional: Trust CV v3 not yet trusted; confirm on a fresh set)"
            if own
            else "no (the gain is the dropped late candidates, not the model: exp - drop0 <= 2 SE)"
        )
        if ok
        else "no"
    )
    mu3, se3 = bs(np.concatenate(allk), rng) if allk else (0.0, 0.0)
    return dict(
        sets=out,
        pooled=dict(d=round(mu, 4), se=round(se, 4)),
        pooled_vs_drop0=dict(d=round(mu2, 4), se=round(se2, 4)),
        pooled_keep=dict(d=round(mu3, 4), se=round(se3, 4)),
        verdict=verdict,
    )


def judge_weights(data, rng):
    mp = idmap()
    w = pd.DataFrame(
        [
            (mp[(S, q)], S, float(x))
            for q, S, x in lines(data, WEIGHT)
            if (S, q) in mp
        ],
        columns=["molecule_id", "cvset", "w"],
    )
    w = w[np.isfinite(w.w) & (w.w >= 0)].drop_duplicates(
        ["cvset", "molecule_id"]
    )
    parts = []
    for S in ANS:
        f = R / f"oof/v3check_505_{S}.parquet"
        if f.exists():
            t = pd.read_parquet(f)
            t["molecule_id"] = t.molecule_id.astype(str)
            t["cvset"] = S
            parts.append(t)
    t = pd.concat(parts, ignore_index=True).merge(
        w, on=["cvset", "molecule_id"], how="left"
    )
    t["w"] = t.w.fillna(0.0)
    if t.w.sum() <= 0:
        return dict(error="no positive weight on a CV molecule")
    out, idx, wt = {}, np.arange(len(t)), t.w.values
    for k, pub in PUBLIC.items():
        d = (t[f"rr_{k}"] - t.rr_chain).values
        m = float((wt * d).sum() / wt.sum())
        bsv = []
        for _ in range(1000):
            i = rng.choice(idx, len(idx))
            s = wt[i].sum()
            bsv.append((wt[i] * d[i]).sum() / s if s > 0 else 0.0)
        out[k] = dict(
            weighted=round(m, 4),
            se=round(float(np.std(bsv)), 4),
            uniform=round(float(d.mean()), 4),
            public=pub,
        )
    closer = sum(
        abs(v["weighted"] - v["public"]) < abs(v["uniform"] - v["public"])
        for v in out.values()
    )
    neg = sum(v["weighted"] < 0 for v in out.values())
    # 11-27 23:35 (after the first result showed the loophole): weights that pile onto molecules no change can move (e.g. C3, rr 0) only
    # shrink every difference toward 0, which is "closer" without being informative -> also at least 3 of the 4 must be negative
    z = float(
        wt[
            (
                t[[f"rr_{k}" for k in PUBLIC]]
                .sub(t.rr_chain, axis=0)
                .abs()
                .sum(axis=1)
                == 0
            ).values
        ].sum()
        / wt.sum()
    )
    ok = closer == 4 and neg >= 3
    return dict(
        changes=out,
        n_weighted=int((t.w > 0).sum()),
        closer=closer,
        negative=neg,
        weight_on_unmoved=round(z, 3),
        verdict="candidate (closer to Public on all four and >= 3 negative)"
        if ok
        else f"no ({closer}/4 closer, {neg}/4 negative)",
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    O, J = H / "out", H / "judged"
    J.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    names = (
        [a.name]
        if a.name
        else sorted(p.name for p in O.iterdir())
        if O.exists()
        else []
    )
    for n in names:
        if (
            not NAME.fullmatch(n)
            or (J / f"{n}.json").exists()
            or not plain(O / n / "rc", 64)
        ):
            continue
        files, pack_ok = verified(O / n)
        if files is None:
            continue  # the data are still on their way
        st = J / f"{n}.started"
        if st.exists() and time.time() - st.stat().st_mtime < 7200:
            continue  # another judge is on it
        res = dict(
            name=n,
            rc=re.sub(r"[^0-9 ]", "", (O / n / "rc").read_text())[:12],
            judged=time.strftime("%m-%d %H:%M"),
            pack_matches=pack_ok,
        )
        if st.exists():
            res["error"] = "the judgement crashed or hung before"
        else:
            st.write_text(time.strftime("%m-%d %H:%M"))
            try:
                for fn, key, fun in (
                    ("rerank_keys.tsv", "rerank", judge_rerank),
                    ("cvweights.tsv", "cvweights", judge_weights),
                ):
                    if fn in files:
                        try:
                            res[key] = fun(files[fn], rng)
                        except Exception as e:
                            res[key] = dict(error=type(e).__name__)
                if "notes.tsv" in files:
                    res["notes"] = {
                        k: float(v)
                        for k, v in lines(files["notes.tsv"], NOTE)[:40]
                    }
                if "post.tsv" in files:
                    res["post"] = {
                        k: v for k, v in lines(files["post.tsv"], NOTE)[:40]
                    }
            except Exception as e:
                res["error"] = f"judge error {type(e).__name__}"
        (J / f"{n}.json").write_text(json.dumps(res, indent=1, default=str))
        st.unlink(missing_ok=True)
        v = "; ".join(
            f"{k}: {res[k].get('verdict', res[k].get('error'))}"
            for k in ("rerank", "cvweights")
            if k in res
        ) or res.get("error", "no output")
        rr = res.get("rerank", {})
        pr = rr.get("pooled")
        sets = rr.get("sets", {})
        with open(
            R / "oof/agentlab.tsv", "a"
        ) as fh:  # exact (oof/ is hidden from the research run)
            fh.write(
                f"{res['judged']}\t{n} rc {res['rc']} | {v}"
                + (
                    f" | pooled d {pr['d']:+.4f} se {pr['se']:.4f}"
                    if pr
                    else ""
                )
                + "\n"
            )
        enough = bool(sets) and all(
            x["covered"] >= MIN_COVER for x in sets.values()
        )
        cw = res.get("cvweights", {})
        coarse = (
            f"pooled d {pr['d']:+.2f}"
            if pr and enough
            else ("fewer than 50 molecules changed per set" if pr else "")
        )
        pub_v = (
            re.sub(r"[^A-Za-z0-9 ():;,/>=+.-]", "", v)
            if (enough or not pr)
            else "rerank: judged (details kept keyed-side)"
        )
        with open(R / "logs/ALERT", "a") as fh:
            fh.write(
                f"{time.strftime('%m-%d %H:%M')} agentlab judged {n} | {pub_v} {coarse} (oof/agentlab.tsv)\n"
            )
        summ = [
            n,
            res["judged"],
            res["rc"],
            "rerank" if pr else "-",
            f"{pr['d']:+.2f}" if pr and enough else "-",
            " ".join(f"{s}:{x['d']:+.2f}" for s, x in sets.items())
            if enough
            else "-",
            "cvweights" if cw.get("changes") else "-",
            f"{cw.get('closer', '-')}/4 closer, {cw.get('negative', '-')}/4 negative"
            if cw.get("changes")
            else "-",
        ]
        sp = R / "research/agentlab_summary.tsv"
        new = not sp.exists()
        with open(sp, "a") as fh:
            if new:
                fh.write(
                    "name\tjudged\trc\trerank\tpooled_d_0.01\tsets_d_0.01\tcvweights\tcvweights_result\n"
                )
            fh.write("\t".join(summ) + "\n")
        print(n, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
