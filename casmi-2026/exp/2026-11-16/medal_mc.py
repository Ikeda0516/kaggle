"""11-16 (user: "メダルを逃す確率も求めてください"): a Monte Carlo of the Private leaderboard from the Public one.

Model (every assumption is a parameter; the report gives the spread over them, not one number):
- Teams with the same Public score (3 decimals) in a bucket of >= gmin teams are copies of a public notebook: they share ONE solution and get the
  same Private score (`split` > 1: the bucket is that many different notebooks). Every other team is its own solution.
- A solution's Public score = its true level + its own noise (SD u_pub; the noise that is common to all solutions does not move ranks).
  True level | Public: normal prior fitted on the solutions with Public >= prior_floor (regression to the mean), then
  Private = true level + noise of SD u_pub * sqrt(n_pub / n_priv). Solutions under `floor` keep their Public score (they cannot reach the lines).
- Ties (identical Private score) are ordered by the leaderboard order (tie="order": earlier submission first) or uniformly (tie="random").
- Our entry: the copy of our cluster's notebook; optionally a 2nd final from another cluster (`hedge`), or our own version with a true paired gain
  `gain` over the copy (noise SD gain_sd on Private) next to the copy; the better of the two finals counts.
- Until the deadline: `growth` multiplies the number of teams; a share `join` of the newcomers copies our cluster's notebook (behind us in the tie),
  and the number of solutions above the cluster is multiplied by `above_x` (new ones drawn like the existing ones).
Not modelled: other teams' second final, a public/private shift of the group mix, medals not being awarded.
Run: tools/dock.sh run python -I exp/2026-11-16/medal_mc.py competition/leaderboard/<zip> --date "2026-11-15 09:18" --score 0.492"""

import argparse, csv, io, json, zipfile
import numpy as np


def cutoffs(n):
    """(gold, silver, bronze) last medal ranks for n teams (Kaggle progression table)."""
    if n < 100:
        return int(n * 0.10), int(n * 0.20), int(n * 0.40)
    if n < 250:
        return 10, int(n * 0.20), int(n * 0.40)
    if n < 1000:
        return 10 + int(n * 0.002), 50, 100
    return 10 + int(n * 0.002), int(n * 0.05), int(n * 0.10)


def medal(rank, n):
    g, s, b = cutoffs(n)
    return (
        "gold"
        if rank <= g
        else "silver"
        if rank <= s
        else "bronze"
        if rank <= b
        else "none"
    )


def load_lb(path):
    z = zipfile.ZipFile(path)
    inf = z.infolist()
    assert len(inf) == 1 and inf[0].file_size < 50_000_000, (
        "unexpected leaderboard archive"
    )
    rows = list(
        csv.DictReader(
            io.TextIOWrapper(
                z.open(inf[0]), encoding="utf-8-sig", errors="replace"
            )
        )
    )
    return [
        dict(
            score=float(r["Score"]),
            date=r["LastSubmissionDate"],
            count=int(r["SubmissionCount"] or 0),
        )
        for r in rows
    ]


def solutions(scores, gmin, split, rng):
    """Per team (leaderboard order) the index of its solution."""
    key = np.round(np.asarray(scores, float), 3)
    sol = np.empty(len(key), int)
    nxt = 0
    for v in np.unique(key):
        idx = np.where(key == v)[0]
        if len(idx) >= gmin:
            part = (
                rng.permutation(len(idx)) % split
                if split > 1
                else np.zeros(len(idx), int)
            )
            sol[idx] = nxt + part
            nxt += split
        else:
            sol[idx] = nxt + np.arange(len(idx))
            nxt += len(idx)
    return sol


def simulate(
    scores,
    me,
    sol,
    *,
    u_pub,
    n_pub=125,
    n_priv=275,
    floor=0.40,
    prior_floor=0.45,
    draws=20000,
    gain=None,
    gain_sd=0.006,
    hedge=None,
    tie="order",
    growth=1.0,
    join=0.6,
    above_x=1.0,
    seed=0,
    chunk=2000,
):
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, float)
    n0 = len(scores)
    S = sol.max() + 1
    size = np.bincount(sol, minlength=S).astype(float)
    pub = np.zeros(S)
    pub[sol] = scores
    mine = sol[me]
    ahead_me = int(
        np.sum(sol[:me] == mine)
    )  # teams of my solution in front of me in the tie
    n = int(round(n0 * growth))
    new = n - n0
    size = size.copy()
    extra_pub = np.zeros(0)
    if new > 0:
        size[mine] += int(
            round(new * join)
        )  # newcomers copying our notebook: behind us in the tie
        top = pub[(pub > pub[mine] + 5e-4)]
        k = min(
            int(round(len(top) * (above_x - 1.0))),
            new - int(round(new * join)),
        )
        if k > 0 and len(top):
            extra_pub = rng.choice(top, k)
    pub_all = np.concatenate([pub, extra_pub])
    size_all = np.concatenate([size, np.ones(len(extra_pub))])
    act = pub_all >= floor
    u_priv = u_pub * np.sqrt(n_pub / n_priv)
    pr = pub_all[pub_all >= prior_floor]
    m = pr.mean() if len(pr) else 0.0
    v = pr.var() if len(pr) else 0.0
    lam = (
        0.0
        if u_pub == 0 and v == 0
        else (1.0 if u_pub == 0 else max(v - u_pub**2, 0.0) / max(v, 1e-12))
    )
    lam = min(max(lam, 0.0), 1.0)
    post_m = np.where(act, m + lam * (pub_all - m), pub_all)
    post_sd = np.where(act, np.sqrt(lam) * u_pub, 0.0)
    pv_sd = np.where(act, u_priv, 0.0)
    g, s_, b = cutoffs(n)
    ranks = []
    hs = None
    if hedge is not None:
        cand = np.where(np.abs(pub - hedge) < 5e-4)[0]
        hs = cand[np.argmax(size[cand])]
    for a in range(0, draws, chunk):
        d = min(chunk, draws - a)
        priv = (
            post_m
            + post_sd * rng.standard_normal((d, len(pub_all)))
            + pv_sd * rng.standard_normal((d, len(pub_all)))
        )
        base = priv[:, mine]
        best = base.copy()
        tied = np.full(d, mine)
        if hs is not None:
            alt = priv[:, hs]
            w = alt > best
            best = np.where(w, alt, best)
            tied = np.where(w, hs, tied)
        own = np.zeros(d, bool)
        if gain is not None:
            alt = base + gain + gain_sd * rng.standard_normal(d)
            own = alt > best
            best = np.where(own, alt, best)
        cnt = ((priv > best[:, None]) * size_all[None, :]).sum(
            1
        )  # teams strictly above
        st = size[tied]
        in_mine = tied == mine
        if tie == "order":
            t_ahead = np.where(
                in_mine, ahead_me, st
            )  # in another cluster we are its latest copy
        else:
            t_ahead = np.floor(
                rng.random(d) * np.where(in_mine, st, st + 1)
            )  # uniform place among the tied teams
        t_ahead = np.where(own, 0, t_ahead)
        ranks.append(1 + cnt + t_ahead)
    r = np.concatenate(ranks)
    return dict(
        n=n,
        gold=float(np.mean(r <= g)),
        silver=float(np.mean((r > g) & (r <= s_))),
        bronze=float(np.mean((r > s_) & (r <= b))),
        none=float(np.mean(r > b)),
        rank_median=int(np.median(r)),
        rank_p10=int(np.percentile(r, 10)),
        rank_p90=int(np.percentile(r, 90)),
        lam=float(lam),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lb")
    ap.add_argument(
        "--date",
        required=True,
        help="our LastSubmissionDate prefix on the leaderboard",
    )
    ap.add_argument("--score", type=float, required=True)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lb = load_lb(a.lb)
    sc = np.array([r["score"] for r in lb])
    cand = [
        i
        for i, r in enumerate(lb)
        if abs(r["score"] - a.score) < 5e-4 and r["date"].startswith(a.date)
    ]
    assert len(cand) == 1, f"our row is not unique: {len(cand)} matches"
    me = cand[0]
    same = np.where(np.abs(sc - a.score) < 5e-4)[0]
    print(
        f"teams {len(sc)}  lines {cutoffs(len(sc))}  our rank {me + 1} (place {me - same[0] + 1} of {len(same)} tied at {a.score}); above the tie {same[0]}"
    )
    out = []
    plans = [
        ("copy only", {}),
        ("copy + 0.488 notebook", dict(hedge=0.488)),
        ("copy + 0.487 notebook", dict(hedge=0.487)),
        ("own, true gain 0", dict(gain=0.0)),
        ("own, true gain +0.005", dict(gain=0.005)),
        ("own, true gain +0.010", dict(gain=0.010)),
        ("own, true gain +0.020", dict(gain=0.020)),
    ]
    futures = [
        ("today's board", dict(growth=1.0)),
        (
            "deadline: teams x1.3, 60% of new copy, above x1.5",
            dict(growth=1.3, join=0.6, above_x=1.5),
        ),
        (
            "deadline: teams x1.3, 30% of new copy, above x2.5",
            dict(growth=1.3, join=0.3, above_x=2.5),
        ),
    ]
    for fname, f in futures:
        print(f"\n== {fname}")
        for pname, p in plans:
            cells = []
            for u in (
                0.004,
                0.007,
                0.010,
                0.014,
            ):  # SD of the difference of two solutions on Public: 0.006 (near-identical notebooks) .. 0.020
                for split in (1, 3):
                    for tie in ("order", "random"):
                        sol = solutions(
                            sc,
                            gmin=10,
                            split=split,
                            rng=np.random.default_rng(1),
                        )
                        r = simulate(
                            sc,
                            me,
                            sol,
                            u_pub=u,
                            tie=tie,
                            draws=a.draws,
                            seed=2,
                            **f,
                            **p,
                        )
                        r.update(
                            future=fname,
                            plan=pname,
                            u_pub=u,
                            split=split,
                            tie=tie,
                        )
                        out.append(r)
                        cells.append(r)
            no = np.array([c["none"] for c in cells])
            si = np.array([c["silver"] + c["gold"] for c in cells])
            go = np.array([c["gold"] for c in cells])
            print(
                f"{pname:26s} miss {no.mean():.2f} ({no.min():.2f}-{no.max():.2f})  silver+ {si.mean():.2f} ({si.min():.2f}-{si.max():.2f})  gold {go.mean():.3f}  median rank {int(np.median([c['rank_median'] for c in cells]))}"
            )
    if a.out:
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
