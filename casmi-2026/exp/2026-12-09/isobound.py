"""12-09 H-ISOBOUND (PLAN.md): why does no added scorer fix the chain's isomer mistakes?

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:tools:exp/2026-12-03:exp/2026-12-04:exp/2026-12-08:exp/2026-12-09):
    python exp/2026-12-09/isobound.py pairs OUT.json            the box: answer vs every same-formula candidate of the s531 list,
                                                             split into hard pairs (candidate above the answer) and easy pairs
                                                             (below); share of pairs where each stored model cosine
                                                             (pc_cv / pciso_cv *.cos.json.gz) prefers the answer, by Tanimoto
    python exp/2026-12-09/isobound.py train OUT.json [MODELS=pciso_ctl,pc_radius] [N=20000]
        held-out train structures (the models' val split, never trained on): query q = a spectrum of structure S1, r1 = another
        spectrum of S1 (same adduct and instrument family, collision energy within 5 eV), r2 = a spectrum of an isomer S2 (same
        formula) under the same conditions. Oracle (a perfect forward model = real spectra): share cos(q, r1) > cos(q, r2).
        Model: share cos(q, pred S1) > cos(q, pred S2) under q's conditions. Also the replicate similarity cos(q, r1), the
        isomer similarity cos(r1, r2), the model's fit cos(q, pred S1) and its isomer contrast cos(pred S1, pred S2), by Tanimoto
        and by whether S2 is a training structure.
Spectra are compared as the models see them: top 64 peaks, square-root intensities, 0.2 Da bins (tools/pcfwd.target_dense).
Tests: tests/test_isobound.py."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

BIN = 0.2
CE_TOL = 5.0
TANI_BINS = (0.0, 0.3, 0.5, 0.7, 1.01)


def binned(mz, it, bin_=BIN):
    """(sorted unique bin indices, summed weights) of a peak list (padding with it <= 0 dropped)."""
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = (mz > 0) & (it > 0) & np.isfinite(mz)
    b = np.floor(mz[ok] / bin_).astype(np.int64)
    u, inv = np.unique(b, return_inverse=True)
    w = np.zeros(len(u))
    np.add.at(w, inv, it[ok])
    return u, w


def bcos(a, b):
    """Cosine of two binned spectra."""
    (ia, wa), (ib, wb) = a, b
    if len(ia) == 0 or len(ib) == 0:
        return 0.0
    _, xa, xb = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
    num = float((wa[xa] * wb[xb]).sum())
    return num / float(np.linalg.norm(wa) * np.linalg.norm(wb) + 1e-12)


def ce_match(a, b, tol=CE_TOL):
    """Both collision energies unknown, or within tol eV."""
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(abs(a - b) <= tol)


def win_share(x, y):
    """Share of pairs with x > y (ties count half)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) == 0:
        return float("nan")
    return float(((x > y) + 0.5 * (x == y)).mean())


def list_pairs(keys, smiles, cos, forms, ans):
    """Pairs (rank of the answer, rank of a same-formula candidate, cos answer, cos candidate, SMILES answer, SMILES candidate)
    of one list; cos holds SMILES -> cosine; only candidates with a cosine and the answer's formula."""
    if ans not in keys:
        return []
    ia = keys.index(ans)
    sa = smiles[ia]
    if sa not in cos or forms.get(sa) is None:
        return []
    out, seen = [], {ans}
    for j, (k, s) in enumerate(zip(keys, smiles, strict=True)):
        if k is None or k in seen or s not in cos or forms.get(s) != forms[sa]:
            continue
        seen.add(k)
        out.append((ia + 1, j + 1, cos[sa], cos[s], sa, s))
    return out


def tani_bin(t):
    for lo, hi in zip(TANI_BINS[:-1], TANI_BINS[1:], strict=True):
        if lo <= t < hi:
            return f"{lo:.1f}-{min(hi, 1.0):.1f}"
    return "nan"


def pairs_cmd(out_path):
    sys.path[:0] = ["src", "tools", "exp/2026-12-03", "exp/2026-12-04", "exp/2026-12-08"]
    from rdkit import Chem, DataStructs  # noqa: PLC0415
    from rdkit.Chem import rdFingerprintGenerator  # noqa: PLC0415

    import allnb_hold as H  # noqa: PLC0415
    import sameenv as E  # noqa: PLC0415
    from pc_cv import formula, smiles_lists  # noqa: PLC0415

    W = Path.home() / "kg/casmi/work/pc"
    stores = {}
    for f in ("pc_cv.json.cos.json.gz", "pciso_cv.json.cos.json.gz"):
        with gzip.open(W / f, "rt") as fh:
            for arm, v in json.load(fh).items():
                stores.setdefault(arm, v)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, forms = {}, {}

    def fp(s):
        if s not in fps:
            m = Chem.MolFromSmiles(s)
            fps[s] = gen.GetFingerprint(m) if m is not None else None
        return fps[s]

    res = {}
    for s in ("np2b2f", "np3", "nk2f", "nkf"):
        ans = H.answers(s)
        mols = sorted(ans)
        path = E.sources(s)["s531snap"]
        keys, smi = E.key_lists(path, mols), smiles_lists(path, set(mols))
        for m in mols:
            for x in smi.get(m, []):
                if x not in forms:
                    forms[x] = formula(x)
        for arm, st in stores.items():
            cos = st.get(s, {})
            rows = []
            for m in mols:
                if m not in keys or m not in smi or len(keys[m]) != len(smi[m]):
                    continue
                for ra, rw, ca, cw, sa, sw in list_pairs(keys[m][:25], smi[m][:25], cos.get(m, {}), forms, ans[m]):
                    fa, fw = fp(sa), fp(sw)
                    t = DataStructs.TanimotoSimilarity(fa, fw) if fa is not None and fw is not None else float("nan")
                    rows.append((rw < ra, ca, cw, t))
            r = {}
            for name, sel in (("hard", [x for x in rows if x[0]]), ("easy", [x for x in rows if not x[0]]), ("all", rows)):
                r[name] = dict(n=len(sel), share=win_share([x[1] for x in sel], [x[2] for x in sel]),
                               by_tanimoto={b: dict(n=len(g), share=win_share([x[1] for x in g], [x[2] for x in g]))
                                            for b in sorted({tani_bin(x[3]) for x in sel})
                                            for g in [[x for x in sel if tani_bin(x[3]) == b]]})
            res.setdefault(arm, {})[s] = r
            print(s, arm, json.dumps({k: (v["n"], round(v["share"], 3)) for k, v in r.items()}), flush=True)
    for arm in stores:  # the two natural-product sets together
        rows = {k: [] for k in ("hard", "easy")}
        for s in ("np2b2f", "np3"):
            for k in rows:
                rows[k].append(res[arm][s][k])
        res[arm]["np_both"] = {k: dict(n=sum(x["n"] for x in v), share=sum(x["share"] * x["n"] for x in v) / max(1, sum(x["n"] for x in v)))
                               for k, v in rows.items()}
        print("np2b2f+np3", arm, json.dumps({k: (v["n"], round(v["share"], 3)) for k, v in res[arm]["np_both"].items()}), flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))


def triplets(struct, group, ce, fid, val, rng, n, per_query=3, max_q_per_struct=3):
    """(q, r1, r2, S2) rows: q and r1 are spectra of the same val structure in one group (adduct x instrument family) with
    matching collision energies; r2 is a spectrum of another structure with the same formula in that group, matching q's
    energy. At most per_query isomers per query and max_q_per_struct queries per structure."""
    order = np.lexsort((struct, group))
    g_s, s_s = group[order], struct[order]
    by_gs = {}
    start = 0
    for i in range(1, len(order) + 1):
        if i == len(order) or g_s[i] != g_s[start] or s_s[i] != s_s[start]:
            by_gs[(int(g_s[start]), int(s_s[start]))] = order[start:i]
            start = i
    by_gf = {}
    for (g, s) in by_gs:
        by_gf.setdefault((g, int(fid[s])), []).append(s)
    out = []
    keys = [k for k in by_gs if val[k[1]]]
    for i in rng.permutation(len(keys)):
        g, s1 = keys[i]
        iso = [s for s in by_gf.get((g, int(fid[s1])), []) if s != s1]
        if not iso:
            continue
        rows = by_gs[(g, s1)]
        nq = 0
        for q in rng.permutation(rows):
            r1s = [r for r in rows if r != q and ce_match(ce[q], ce[r])]
            if not r1s:
                continue
            r1 = r1s[int(rng.integers(len(r1s)))]
            got = 0
            for s2 in rng.permutation(iso):
                r2s = [r for r in by_gs[(g, int(s2))] if ce_match(ce[q], ce[r])]
                if not r2s:
                    continue
                out.append((int(q), int(r1), int(r2s[int(rng.integers(len(r2s)))]), int(s2)))
                got += 1
                if got >= per_query:
                    break
            nq += got > 0
            if nq >= max_q_per_struct:
                break
        if len(out) >= n:
            break
    return out[:n]


def train_cmd(out_path, models, n):
    import pandas as pd  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from rdkit import Chem, DataStructs  # noqa: PLC0415
    from rdkit.Chem import rdFingerprintGenerator  # noqa: PLC0415

    import pcfwd as P  # noqa: PLC0415

    D = P.D
    Z = np.load(f"{D}/specs64.npz")
    MZ, IT, PREC, NPK = Z["mz"], Z["it"], Z["prec"], Z["npk"]
    M = np.load(f"{D}/train_meta.npz")
    struct, adduct, mode, instr, ce = (M[k] for k in ("struct", "adduct", "mode", "instr", "ce"))
    st = pd.read_parquet(f"{D}/structs.parquet", columns=["ik14c", "smiles", "formula"])
    excl = set(json.loads((Path(D) / "pc/box_answers.json").read_text()))
    ex = st.ik14c.isin(excl).values
    val = P.val_struct(st.ik14c.values, 0.02) & ~ex
    fid = pd.factorize(st.formula.values)[0]
    C = P.load_clouds(f"{D}/pc/clouds.npz")
    has = np.zeros(len(st), bool)
    has[: len(C["ok"])] = C["ok"]
    ok = (adduct >= 0) & (NPK >= 3) & has[struct] & ~ex[struct]
    idx = np.where(ok)[0]
    group = (adduct[idx].astype(np.int64) * 8 + instr[idx].astype(np.int64))
    rng = np.random.default_rng(0)
    trip = triplets(struct[idx], group, ce[idx].astype(np.float64), fid, val, rng, n)
    trip = [(idx[q], idx[r1], idx[r2], s2) for q, r1, r2, s2 in trip]
    print("triplets", len(trip), "val structures", len({int(struct[q]) for q, _, _, _ in trip}), flush=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fpc = {}

    def fp(s):
        if s not in fpc:
            m = Chem.MolFromSmiles(st.smiles.iat[s])
            fpc[s] = gen.GetFingerprint(m) if m is not None else None
        return fpc[s]

    spec = {}

    def sp(i):
        if i not in spec:
            spec[i] = binned(MZ[i], IT[i])
        return spec[i]

    rows = []
    for q, r1, r2, s2 in trip:
        s1 = int(struct[q])
        a, b = fp(s1), fp(s2)
        rows.append(dict(q=int(q), s1=s1, s2=int(s2), rep=bcos(sp(q), sp(r1)), iso_q=bcos(sp(q), sp(r2)), iso_rr=bcos(sp(r1), sp(r2)),
                         tani=float(DataStructs.TanimotoSimilarity(a, b)) if a is not None and b is not None else float("nan"),
                         s2_val=bool(val[s2]), tims=int(instr[q]) == 0, ad=int(adduct[q])))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name in models:
        model = P.load_model(f"{D}/pc/{name}/model.pt", dev)
        c1, c2, c12 = model_cos(model, P, C, rows, MZ, IT, PREC, adduct, mode, instr, ce, dev)
        for r, x, y, z in zip(rows, c1, c2, c12, strict=True):
            r[f"{name}_fit"], r[f"{name}_dec"], r[f"{name}_pp"] = float(x), float(y), float(z)
        del model
    res = dict(n=len(rows), models=models, summary=summarise_train(rows, models))
    print(json.dumps(res["summary"]["all"], indent=None), flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    pd.DataFrame(rows).to_parquet(str(out_path) + ".rows.parquet")


def model_cos(model, P, C, rows, MZ, IT, PREC, adduct, mode, instr, ce, dev, bs=128):
    """cos(q, pred S1), cos(q, pred S2), cos(pred S1, pred S2) under q's conditions."""
    import torch  # noqa: PLC0415

    out = [np.zeros(len(rows), np.float32) for _ in range(3)]
    order = np.argsort([len(P.cloud_of(C, r["s1"])[0]) for r in rows], kind="stable")
    T = lambda a, dt=None: torch.as_tensor(a, device=dev, dtype=dt)  # noqa: E731
    amp = str(dev).startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8
    with torch.no_grad():
        for i in range(0, len(order), bs):
            sel = order[i:i + bs]
            q = np.array([rows[j]["q"] for j in sel])
            preds = []
            for key in ("s1", "s2"):
                feats, xyz, adj, amask = (T(a) for a in P.pad([P.cloud_of(C, rows[j][key]) for j in sel]))
                nm = P.neutral_mass(PREC[q], adduct[q]).astype(np.float32)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    p = model(feats, xyz, adj, amask, T(adduct[q].astype(np.int64)), T(mode[q].astype(np.int64)),
                              T(instr[q].astype(np.int64)), T(ce[q].astype(np.float32)), T(nm), T((PREC[q] / P.BIN).astype(np.int64)))
                preds.append(p.float())
            t = P.target_dense(T(MZ[q]), T(IT[q]))
            for k, v in enumerate((P.cos_rows(preds[0], t), P.cos_rows(preds[1], t), P.cos_rows(preds[0], preds[1]))):
                out[k][sel] = v.cpu().numpy()
    return out


def summarise_train(rows, models):
    def part(sel):
        if not sel:
            return dict(n=0)
        d = dict(n=len(sel), oracle_share=win_share([r["rep"] for r in sel], [r["iso_q"] for r in sel]),
                 rep_median=float(np.median([r["rep"] for r in sel])), iso_median=float(np.median([r["iso_rr"] for r in sel])),
                 iso_ge_rep_share=float(np.mean([r["iso_rr"] >= r["rep"] for r in sel])))
        for m in models:
            d[m] = dict(share=win_share([r[f"{m}_fit"] for r in sel], [r[f"{m}_dec"] for r in sel]),
                        fit_median=float(np.median([r[f"{m}_fit"] for r in sel])),
                        pred_pair_median=float(np.median([r[f"{m}_pp"] for r in sel])))
        return d

    out = dict(all=part(rows))
    out["s2_val"] = part([r for r in rows if r["s2_val"]])
    out["s2_train"] = part([r for r in rows if not r["s2_val"]])
    out["tims"] = part([r for r in rows if r["tims"]])
    out["by_tanimoto"] = {b: part([r for r in rows if tani_bin(r["tani"]) == b]) for b in sorted({tani_bin(r["tani"]) for r in rows})}
    hard = [r for r in rows if r["iso_rr"] >= 0.8]
    out["real_isomers_cos_ge_0.8"] = part(hard)
    return out


def main():
    cmd, out = sys.argv[1], sys.argv[2]
    opt = dict(a.split("=", 1) for a in sys.argv[3:])
    if cmd == "pairs":
        return pairs_cmd(out) or 0
    if cmd == "train":
        return train_cmd(out, opt.get("MODELS", "pciso_ctl,pc_radius").split(","), int(opt.get("N", 20000))) or 0
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
