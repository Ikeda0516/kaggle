#!/usr/bin/env python3
"""11-28 (PLAN.md, the 11/30-12/3 autopilot): the final-pick candidates on every CV set with chain runs of both families, in Trust CV v4
(class prior 0.20 / 0.45 / 0.35; inside class 1: A1 0.5 + B1 0.5; class 2: N2 + A2 (natural products) 0.75 + K2 0.25; class 3: N3 + C3 + K3),
each paired per molecule with the 0.505 chain (molecule bootstrap SE inside each part) -> oof/auto_report.md.
Inputs: oof/armsp5_ma5_<set>.parquet (0.505 family: rr_base, rr_base_p5) and oof/armsp5_ma509_<set>.parquet (0.509 family: rr_base,
rr_kmax1, rr_kmax0 and their _p5), written by exp/2026-11-28/arms_p5.py."""

import glob, os, re, time
import numpy as np, pandas as pd

R = os.environ.get("CASMI_REPO", "/mnt/c/Users/xlq/large/kg/casmi")
PARTS = [
    ("c1_A1", 0.10, ("A1",)),
    ("c1_B1", 0.10, ("B1",)),
    ("c2_NP", 0.3375, ("N2", "A2")),
    ("c2_K2", 0.1125, ("K2",)),
    ("c3", 0.35, ("N3", "C3", "K3")),
]
CANDS = [
    ("p5d1 = 0.505 + P5 off", "a", "rr_base_p5"),
    ("0.509", "b", "rr_base"),
    ("0.511 (kmax1)", "b", "rr_kmax1"),
    ("0.511 + P5 off", "b", "rr_kmax1_p5"),
    ("kmax0", "b", "rr_kmax0"),
    ("kmax0 + P5 off", "b", "rr_kmax0_p5"),
    ("0.505, P5 cell off", "a", "rr_p5off"),
    ("0.511, P5 cell off", "b", "rr_k1p5off"),
    ("0.505 + P5 gate 0.5", "a", "rr_base_p5g"),
    ("0.511 + P5 gate 0.5", "b", "rr_kmax1_p5g"),
]


def v4(d, grp, rng, n=2000):
    ok = ~np.isnan(d)
    d, grp = d[ok], grp[ok]  # sets without this arm are left out
    parts = [(nm, w, d[np.isin(grp, gs)]) for nm, w, gs in PARTS]
    parts = [(nm, w, x) for nm, w, x in parts if len(x)]
    if not parts:
        return np.nan, np.nan, ""
    W = sum(w for _, w, _ in parts)
    m = sum(w * x.mean() for _, w, x in parts) / W
    bs = [
        sum(w * rng.choice(x, len(x)).mean() for _, w, x in parts) / W
        for _ in range(n)
    ]
    return (
        m,
        float(np.std(bs)),
        " ".join(f"{nm}({len(x)}) {x.mean():+.4f}" for nm, w, x in parts),
    )


def main():
    rows = []
    for fa in sorted(glob.glob(f"{R}/oof/armsp5_ma5_*.parquet")):
        S = re.sub(r"^armsp5_ma5_|\.parquet$", "", os.path.basename(fa))
        fb = f"{R}/oof/armsp5_ma509_{S}.parquet"
        if not os.path.exists(fb):
            continue
        a = pd.read_parquet(fa)
        b = pd.read_parquet(fb)
        k = ["molecule_id", "cv"]
        a = a.rename(columns={c: f"{c}_a" for c in a.columns if c not in k})
        b = b.rename(columns={c: f"{c}_b" for c in b.columns if c not in k})
        m = a.merge(b, on=k, how="inner")
        m["grp"] = m["set_a"]
        rows.append(m)
    out = [
        f"# CASMI auto report {time.strftime('%m-%d %H:%M')} (exp/2026-11-28/auto_report.py)",
        "",
    ]
    if not rows:
        out.append("no set has both families yet")
        open(f"{R}/oof/auto_report.md", "w").write("\n".join(out) + "\n")
        return
    M = pd.concat(rows, ignore_index=True)
    rng = np.random.default_rng(0)
    base = M["rr_base_a"].to_numpy()
    out += [
        f"sets: {', '.join(sorted(M.cv.unique()))} ({len(M)} molecules); baseline = the 0.505 chain",
        "",
        "| candidate | Trust CV v4 vs 0.505 | SE | per part |",
        "|---|---|---|---|",
    ]
    for name, fam, col in CANDS:
        c = f"{col}_{fam}"
        if c not in M:
            continue
        d = M[c].to_numpy() - base
        mu, se, parts = v4(d, M.grp.to_numpy(), rng)
        out.append(f"| {name} | {mu:+.4f} | {se:.4f} | {parts} |")
    out += [
        "",
        "| set | n | 0.505 | " + " | ".join(n for n, _, _ in CANDS) + " |",
        "|---|---|---|" + "---|" * len(CANDS),
    ]
    for S, g in M.groupby("cv"):
        out.append(
            f"| {S} | {len(g)} | {g.rr_base_a.mean():.4f} | "
            + " | ".join(
                f"{g[f'{c}_{f}'].mean():.4f}" if f"{c}_{f}" in g else "-"
                for _, f, c in CANDS
            )
            + " |"
        )
    if "rr_kmax1_b" in M and "rr_base_p5_a" in M:
        d = M["rr_base_p5_a"].to_numpy() - M["rr_kmax1_b"].to_numpy()
        mu, se, parts = v4(d, M.grp.to_numpy(), rng)
        out += ["", f"p5d1 - 0.511 (v4): {mu:+.4f} se {se:.4f} | {parts}"]
    open(f"{R}/oof/auto_report.md", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
