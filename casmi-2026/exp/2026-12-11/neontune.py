#!/usr/bin/env python3
"""12-11 H-TUNE (PLAN.md): replay neon17's ranks 2-25 order from its dump (exp/2026-12-11/neondump.py) for a grid of
(alpha_jn, w_log, rrf_alpha), choose on the tune half of the four box sets, read the hold half and ev250 once.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-11/neontune.py OUT.json [TAG=s531neondump] [CHECK=s531neon]
TAG's runs left own/TAG@SET/neon17_dump.json (JSON only) and submission.csv. Steps:
  1. reproduction: the default point replayed must give TAG's own lists on every dumped molecule; if not, no choice is made.
     TAG's lists against CHECK's (an earlier run without the dump) are reported.
  2. the grid on the tune half (md5 parity of the answer key, as exp/2026-12-09/isdb_cv.half), v4 weights over the clean rows
     (np3 without MULTIPLEX), as exp/2026-12-09/no7_judge.py.
  3. the chosen point against the default on hold (v4 difference, bootstrap SE) and on ev250 (paired mean, SE).
Pass: hold d >= SE and ev250 d >= -SE. Tests: tests/test_neontune.py."""

import csv
import itertools
import json
import sys
import uuid
from pathlib import Path

import numpy as np

W_LOGS = (0.0, 0.1, 0.2, 0.31, 0.45, 0.6, 0.8, 1.0, 1.5)
ALPHAS = (0.0, 0.25, 0.45, 0.65, 0.85, 1.0)
RRFS = (0.0, 0.25, 0.5, 0.75)
GRID = tuple((a, w, r) for a, w, r in itertools.product(ALPHAS, W_LOGS, RRFS))
DEFAULT = (0.45, 0.31, 0.25)


def zscore(v, valid):
    """The neon17 cell's _zscore (neon_5neural_fusion.py): z over the finite valid entries, zeros elsewhere."""
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v) & np.asarray(valid, dtype=bool)
    if ok.sum() < 2:
        return np.zeros(len(v), dtype=np.float64)
    sd = float(v[ok].std())
    if sd < 1e-8:
        return np.zeros(len(v), dtype=np.float64)
    out = np.zeros(len(v), dtype=np.float64)
    out[ok] = (v[ok] - float(v[ok].mean())) / sd
    return out


def order(x, a, w, r):
    """Return the order of x's top25 (rank 1 kept) under (alpha_jn a, w_log w, rrf_alpha r), as the cell computes it."""
    valid = np.asarray(x["valid"], dtype=bool)
    sig_self = np.asarray(x["sig_self"], dtype=np.float64)
    use_jn = x.get("jn4_z") is not None and a > 0.0
    lin = (1.0 - a) * sig_self + a * np.asarray(x["jn4_z"], dtype=np.float64) if use_jn else sig_self
    z_lin = zscore(lin, valid)
    if r > 0.0:
        z_rrf = np.asarray(x["z_rrf"] if use_jn else x["z_rrf_self"], dtype=np.float64)
        sig = zscore((1.0 - r) * z_lin + r * z_rrf, valid)
    else:
        sig = z_lin
    k = len(sig_self)
    sc = -np.log1p(np.arange(k, dtype=np.float64)) + w * sig
    return np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")]).astype(int)


def rr(keys, idx, ans, top=25):
    """Reciprocal rank of ans in keys taken in the order idx (first occurrence; 0 when absent)."""
    for p, i in enumerate(list(idx)[:top]):
        if i < len(keys) and keys[i] is not None and keys[i] == ans:
            return 1.0 / (p + 1)
    return 0.0


def choose(tune):
    """tune: {point: value}. The best; a tie goes to DEFAULT, else to the point nearest DEFAULT (scaled by each axis's span)."""
    best = max(tune.values())
    tied = [p for p, v in tune.items() if v >= best - 1e-12]
    if DEFAULT in tied:
        return DEFAULT
    span = (max(ALPHAS) - min(ALPHAS), max(W_LOGS) - min(W_LOGS), max(RRFS) - min(RRFS))
    return min(tied, key=lambda p: (sum(abs(p[i] - DEFAULT[i]) / span[i] for i in range(3)), p))


def verdict(hold, ev):
    ok1 = hold["diff"] >= hold["se"]
    ok2 = ev["diff"] >= -ev["se"]
    return bool(ok1), bool(ok2), bool(ok1 and ok2)


def dump_keys(E, root, tag, s, tmp):
    """Return (rows of the dump by molecule, {mid: key per top25 position}) for TAG@s."""
    d = json.loads((root / "own" / f"{tag}@{s}" / "neon17_dump.json").read_text())
    rows = {str(x["mid"]): x for x in d["rows"]}
    f = tmp / f"neontune_{uuid.uuid4().hex}.csv"
    with open(f, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["molecule_id", "smiles"])
        for m, x in rows.items():
            wr.writerow([m, ";".join(x["top25"])])
    try:
        keys = E.key_lists(f, sorted(rows))
    finally:
        f.unlink(missing_ok=True)
    return d, rows, keys


def main():
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08", "exp/2026-12-09"]
    import pandas as pd  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    import varfuse as V  # noqa: PLC0415
    from isdb_cv import half  # noqa: PLC0415
    from no7_judge import drop_multiplex, paired  # noqa: PLC0415
    from stagewise import answers_of  # noqa: PLC0415

    out = Path(sys.argv[1])
    opt = dict(x.split("=", 1) for x in sys.argv[2:])
    tag, check = opt.get("TAG", "s531neondump"), opt.get("CHECK", "s531neon")
    root, tmp = H.ROOT, H.ROOT / "tmp"
    tmp.mkdir(exist_ok=True)
    rows, lists = V.load([tag, check])
    a3 = pd.read_parquet(Path.home() / "kg/casmi/work/chain/ans_np3.parquet")
    mp = dict(zip(a3.molecule_id.astype(str), a3.multiplex.astype(bool), strict=True))
    clean = drop_multiplex(rows, mp)
    res = dict(tag=tag, check=check, n_rows=len(rows), n_clean=len(clean), defaults=dict(zip(("alpha_jn", "w_log", "rrf_alpha"), DEFAULT)))

    dumped, dkeys, meta = {}, {}, {}
    for s in (*H.SETS, "ev250"):
        d, r_, k_ = dump_keys(E, root, tag, s, tmp)
        meta[s] = dict(alpha_jn=d["alpha_jn"], w_log=d["w_log"], rrf_alpha=d["rrf_alpha"], n=len(r_))
        for m, x in r_.items():
            dumped[(s, m)] = x
            dkeys[(s, m)] = k_.get(m, [])
    res["dump"] = meta
    if any((v["alpha_jn"], v["w_log"], v["rrf_alpha"]) != DEFAULT for v in meta.values()):
        res["stop"] = "the runs did not use the default point"

    # 1. reproduction
    bad, n_rep = [], 0
    for (s, m), x in dumped.items():
        if s == "ev250" or (s, m) not in lists[tag]:
            continue
        n_rep += 1
        o = order(x, *DEFAULT)
        mine = [dkeys[(s, m)][i] if i < len(dkeys[(s, m)]) else None for i in o]
        run = lists[tag][(s, m)][: len(mine)]
        if mine != run:
            bad.append(f"{s}/{m}")
    same = sum(1 for k in lists[tag] if lists[tag][k] == lists[check].get(k))
    res["reproduction"] = dict(replayed=n_rep, mismatched=len(bad), first=bad[:10], same_as_check=same, of=len(lists[tag]))
    # 12-11 10:57 amendment (before any number): TAG against CHECK is reported only; a run-to-run difference of the chain would
    # show there too, while the replay of TAG's own run is what makes the grid valid
    if bad:
        res.setdefault("stop", "the replay does not reproduce the run")
    if "stop" in res:
        out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return 1

    # 2. the grid on tune
    def rr_rows(rs, p):
        v = np.zeros(len(rs))
        for i, (s, m, _, a) in enumerate(rs):
            if (s, m) in dumped:
                v[i] = rr(dkeys[(s, m)], order(dumped[(s, m)], *p), a)
            else:
                k = lists[tag].get((s, m), [])[:25]
                v[i] = 1.0 / (k.index(a) + 1) if a in k else 0.0
        return v

    tune_rows = [x for x in clean if half(x[3]) == 0]
    hold_rows = [x for x in clean if half(x[3]) == 1]
    wt, _ = H.weights(tune_rows)
    tune = {p: float(wt @ rr_rows(tune_rows, p)) for p in GRID}
    pick = choose(tune)
    top = sorted(tune.items(), key=lambda t: -t[1])[:15]
    res["tune"] = dict(n=len(tune_rows), default=tune[DEFAULT], neon_off=tune[(DEFAULT[0], 0.0, DEFAULT[2])],
                       best=[dict(alpha_jn=p[0], w_log=p[1], rrf_alpha=p[2], v4=v) for p, v in top])
    res["choice"] = dict(alpha_jn=pick[0], w_log=pick[1], rrf_alpha=pick[2], is_default=pick == DEFAULT)

    # 3. hold and ev250, read once
    wh, parts = H.weights(hold_rows)
    dh = rr_rows(hold_rows, pick) - rr_rows(hold_rows, DEFAULT)
    hold = dict(n=len(hold_rows), diff=round(float(wh @ dh), 5), se=round(H.boot_se(dh, parts, wh), 5),
                better=int((dh > 0).sum()), worse=int((dh < 0).sum()), sets={})
    for s in H.SETS:
        ix = [i for i, x in enumerate(hold_rows) if x[0] == s]
        hold["sets"][s] = dict(n=len(ix), diff=round(float(dh[ix].mean()), 5) if ix else 0.0)
    ans = answers_of("ev250")
    mols = sorted(ans)
    base_ev = E.key_lists(root / "own" / f"{tag}@ev250" / "submission.csv", mols)

    def rr_ev(p):
        v = np.zeros(len(mols))
        for i, m in enumerate(mols):
            if ("ev250", m) in dumped:
                v[i] = rr(dkeys[("ev250", m)], order(dumped[("ev250", m)], *p), ans[m])
            else:
                k = base_ev.get(m, [])[:25]
                v[i] = 1.0 / (k.index(ans[m]) + 1) if ans[m] in k else 0.0
        return v

    ev = paired(rr_ev(pick), rr_ev(DEFAULT))
    ok1, ok2, passed = verdict(hold, ev)
    res.update(hold=hold, ev250=ev, rule=dict(hold_d_ge_se=ok1, ev250_d_ge_minus_se=ok2, passed=passed))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
