"""12-08 H-MULTIFAM (PLAN.md; user 12-08 15:25: 「多様なモデルでのアンサンブルを行いましたでしょうか。例えば、GBDT・ニューラルネット・
線形モデル・k近傍法・ERT・ランダムフォレスト・RGF・FFM・そのほか、論文や公開codeやdiscussionに登場するものなど」): an equal-weight
ensemble of diverse model families over rank-only features of several lists made in the same box, judged on the Trust CV hold half.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib:pylib_mf:tools:exp/2026-12-03:exp/2026-12-04):
    python exp/2026-12-08/multifam.py OUT.json POOL [--base=n523snapP5] [--report=n523snap] [--snaps=TAG] [--gpu]
        [--families=gbdt,xgb,...] [--p5 [--save-lists=PATH]]
        [--save-train=PATH.npz] [--swap] [--train-frac=F] [--train-all] [--loso=SET] [--perm=SEED]
POOL: comma-separated names of exp/2026-12-04/sameenv.py's sources (may be empty with --snaps). --snaps=TAG[:C1+C2],TAG2... adds those runs' stage
snapshots own/TAG@SET/snap_cNN.csv as lists TAG_cNN: for every cell NN that any set has, each set's last snapshot at or before NN
(its first one if none). The base and the report lists are always features too.
Features (rank only; no priors, no scorer values: the stacking's Public falls were traced to those, EXP-092..095): per list the
rank (ABSENT = 26 if absent) and 1/rank (0 if absent); the number of lists holding the candidate, the mean and the max of 1/rank.
Candidates: the union of the lists' top 25 keys (the base's order first). Label: key == answer (InChIKey-14).
Every family is trained on the tune half (casmi.lab.chem.half == 0) with fixed settings (no tuning); each family's hold list is
its top 25 (ties: the base's order). The ensemble is the equal-weight mean of the families' within-molecule z-scores. Only the
ensemble is judged (fuse2.compare on the hold half against the base): (a) > +2 SE, (b) no set below -2 SE. --p5 also reports the ensemble with the P5 candidates put back where the report list (with
P5) has them, against the report list (the submission's form; the base is that run without P5). The families' numbers
are reported, never used to choose. Untrusted list files are read only through sameenv.key_lists (the screening's child).
Tests: tests/test_multifam.py."""

import json
import sys
import time
from pathlib import Path

import numpy as np

TOP = 25
ABSENT = 26
JOBS = 12  # DL-BoxII is shared


def last_at_or_before(avail, cell):
    """Return the largest available cell <= cell (the smallest available one if there is none)."""
    le = [c for c in avail if c <= cell]
    return max(le) if le else min(avail)


def build(rows, lists, names, base):
    """Return the candidates and their rank-only features.

    rows: [(set, mol, group, answer)]; lists: {name: {(set, mol): [keys]}}; names: the lists used as features, in order.
    Candidates of a row: the union of the top 25 of every list (the base's order first, then the lists' order); a row without
    any candidate gives none. gid is the row index (non-decreasing)."""
    L = len(names)
    X, y, gid, keys, brank = [], [], [], [], []
    for i, (s, m, _, ans) in enumerate(rows):
        per = [lists[v].get((s, m), [])[:TOP] for v in names]
        bl = lists[base].get((s, m), [])[:TOP]
        pos = []
        for p in per:
            q = {}
            for j, k in enumerate(p):
                q.setdefault(k, j + 1)  # the first position, as allnb_hold.rr_of counts it
            pos.append(q)
        bpos = {}
        for j, k in enumerate(bl):
            bpos.setdefault(k, j + 1)
        order, seen = [], set()
        for k in bl + [k for p in per for k in p]:
            if k not in seen:
                seen.add(k)
                order.append(k)
        for k in order:
            r = [q.get(k, ABSENT) for q in pos]
            rr = [1.0 / x if x < ABSENT else 0.0 for x in r]
            X.append(r + rr + [sum(x < ABSENT for x in r), sum(rr) / L, max(rr)])
            y.append(int(k == ans))
            gid.append(i)
            keys.append(k)
            brank.append(bpos.get(k, ABSENT))
    cols = [f"rank_{v}" for v in names] + [f"rr_{v}" for v in names] + ["n_lists", "mean_rr", "max_rr"]
    return dict(X=np.asarray(X, np.float32).reshape(-1, len(cols)), y=np.asarray(y, np.int8),
                gid=np.asarray(gid, np.int64), keys=keys, brank=np.asarray(brank, np.int64), cols=cols)


def zmean(scores, gid):
    """Return the equal-weight mean over families of the within-group z-scores (a constant group gives 0)."""
    _, inv = np.unique(gid, return_inverse=True)
    n = np.bincount(inv).astype(float)
    out = np.zeros(len(gid))
    for sc in scores:
        sc = np.asarray(sc, float)
        mu = np.bincount(inv, sc) / n
        var = np.maximum(np.bincount(inv, sc * sc) / n - mu * mu, 0.0)
        sd = np.sqrt(var)[inv]
        dev = sc - mu[inv]
        out += np.divide(dev, sd, out=np.zeros(len(gid)), where=sd > 1e-12 * (1 + np.abs(mu[inv])))
    return out / max(len(scores), 1)


def to_lists(rows, gid, keys, score, brank, k=TOP):
    """Return {(set, mol): the top k keys by score}; ties go to the base's order, then the key."""
    order = np.lexsort((np.asarray(keys), np.asarray(brank), -np.asarray(score, float), np.asarray(gid)))
    out = {}
    for j in order:
        r = rows[gid[j]]
        lst = out.setdefault((r[0], r[1]), [])
        if len(lst) < k:
            lst.append(keys[j])
    return out


def reinsert(p5_list, p5off_list, ens_list, k=TOP):
    """Return the ensemble's list with the P5 candidates put back where the P5 list has them (the submission's form): P5
    candidates = keys of p5_list[:k] that p5off_list lacks; they keep their positions, the other slots take the ensemble's
    order without them."""
    off = set(p5off_list)
    top = p5_list[:k]
    p5 = {j: x for j, x in enumerate(top) if x not in off}
    rest = iter([x for x in ens_list if x not in set(p5.values())])
    out = []
    for j in range(k):
        x = p5.get(j)
        if x is None:
            x = next(rest, None)
            if x is None:
                break
        out.append(x)
    return out + [x for x in p5.values() if x not in out]


def _sizes(g):
    """Return the sizes of the consecutive groups of a non-decreasing g."""
    return np.unique(g, return_counts=True)[1]


def fam_gbdt(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    import lightgbm as lgb
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=60 if fast else 400, learning_rate=0.05, num_leaves=31,
                       min_child_samples=5 if fast else 20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       random_state=0, n_jobs=JOBS, verbose=-1)
    m.fit(Xtr, ytr, group=_sizes(gtr))
    return m.predict(Xte)


def fam_xgb(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    import xgboost as xgb
    m = xgb.XGBRanker(objective="rank:pairwise", n_estimators=60 if fast else 400, learning_rate=0.05, max_depth=6,
                      subsample=0.8, colsample_bytree=0.8, tree_method="hist", random_state=0, n_jobs=JOBS)
    m.fit(Xtr, ytr, qid=gtr)
    return m.predict(Xte)


def fam_cat(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    from catboost import CatBoostRanker, Pool
    m = CatBoostRanker(loss_function="YetiRank", iterations=60 if fast else 600, learning_rate=0.05, depth=6,
                       random_seed=0, verbose=False, thread_count=JOBS, allow_writing_files=False)
    m.fit(Pool(Xtr, ytr, group_id=gtr))
    return m.predict(Xte)


def fam_linear(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    m.fit(Xtr, ytr)
    return m.decision_function(Xte)


def fam_knn(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10 if fast else 50, weights="distance",
                                                             n_jobs=JOBS))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def _forest(cls, Xtr, ytr, Xte, fast):
    m = cls(n_estimators=100 if fast else 500, min_samples_leaf=5, n_jobs=JOBS, random_state=0)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def fam_ert(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    from sklearn.ensemble import ExtraTreesClassifier
    return _forest(ExtraTreesClassifier, Xtr, ytr, Xte, fast)


def fam_rf(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    from sklearn.ensemble import RandomForestClassifier
    return _forest(RandomForestClassifier, Xtr, ytr, Xte, fast)


def fam_rgf(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    from rgf.sklearn import RGFClassifier
    m = RGFClassifier(max_leaf=200 if fast else 2000, algorithm="RGF_Sib", test_interval=100, verbose=0)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def _buckets(r):
    """Return the rank buckets: absent 0, 1, 2, 3, 4-5 -> 4, 6-10 -> 5, 11-25 -> 6."""
    b = np.zeros(r.shape, np.int64)
    b[r == 1], b[r == 2], b[r == 3] = 1, 2, 3
    b[(r >= 4) & (r <= 5)] = 4
    b[(r >= 6) & (r <= 10)] = 5
    b[(r >= 11) & (r <= TOP)] = 6
    return b


def ffm_index(X, cols):
    """Return (feature index per field [N, F], number of fields F, number of features): field = a list (its rank bucket)
    plus one field for the number of lists holding the candidate (0..10)."""
    L = sum(c.startswith("rank_") for c in cols)
    b = _buckets(X[:, :L]) + 7 * np.arange(L)[None, :]
    n = np.minimum(X[:, cols.index("n_lists")].astype(np.int64), 10)
    return np.concatenate([b, (7 * L + n)[:, None]], axis=1), L + 1, 7 * L + 11


def fam_ffm(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    import torch
    torch.manual_seed(0)
    itr, F, nf = ffm_index(Xtr, cols)
    ite, _, _ = ffm_index(Xte, cols)
    k = 4

    class FFM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Embedding(nf, 1)
            self.V = torch.nn.Embedding(nf, F * k)
            self.b = torch.nn.Parameter(torch.zeros(1))
            torch.nn.init.zeros_(self.w.weight)
            torch.nn.init.normal_(self.V.weight, std=0.01)
            self.iu = torch.triu_indices(F, F, 1)

        def forward(self, idx):
            e = self.V(idx).view(idx.shape[0], F, F, k)  # e[b, f, g]: field f's feature toward field g
            p = (e * e.transpose(1, 2)).sum(-1)
            return self.b + self.w(idx).sum((1, 2)) + p[:, self.iu[0], self.iu[1]].sum(1)

    m = FFM().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=0.05 if fast else 0.01)
    xi = torch.as_tensor(itr, device=dev)
    yy = torch.as_tensor(ytr.astype(np.float32), device=dev)
    bs = 512 if fast else 4096
    g = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(200 if fast else 8):
        perm = torch.randperm(len(xi), generator=g).to(dev)
        for s in range(0, len(xi), bs):
            ix = perm[s:s + bs]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(xi[ix]), yy[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        te = torch.as_tensor(ite, device=dev)
        return torch.cat([m(te[s:s + 16384]) for s in range(0, len(te), 16384)]).cpu().numpy()


def fam_nn(Xtr, ytr, gtr, Xte, cols, dev, fast=False):
    """A 2-layer MLP (128) trained listwise: softmax over each molecule's candidates (molecules with an answer only)."""
    import torch
    torch.manual_seed(0)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (Xtr - mu) / sd
    starts = np.r_[0, np.flatnonzero(np.diff(gtr)) + 1]
    ends = np.r_[starts[1:], len(gtr)]
    keep = [(a, b) for a, b in zip(starts, ends, strict=True) if ytr[a:b].any()]
    C = max(b - a for a, b in keep)
    P = np.zeros((len(keep), C, Z.shape[1]), np.float32)
    M = np.zeros((len(keep), C), bool)
    T = np.zeros(len(keep), np.int64)
    for i, (a, b) in enumerate(keep):
        P[i, : b - a], M[i, : b - a], T[i] = Z[a:b], True, int(np.argmax(ytr[a:b]))
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], 128), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                              torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=0.01 if fast else 1e-3, weight_decay=1e-5)
    Pt, Mt, Tt = (torch.as_tensor(x, device=dev) for x in (P, M, T))
    g = torch.Generator(device="cpu").manual_seed(0)
    bs = 64
    for _ in range(200 if fast else 40):
        net.train()
        perm = torch.randperm(len(Pt), generator=g).to(dev)
        for s in range(0, len(Pt), bs):
            ix = perm[s:s + bs]
            lo = net(Pt[ix]).squeeze(-1).masked_fill(~Mt[ix], -1e9)
            loss = torch.nn.functional.cross_entropy(lo, Tt[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        te = torch.as_tensor(((Xte - mu) / sd).astype(np.float32), device=dev)
        return torch.cat([net(te[s:s + 16384]).squeeze(-1) for s in range(0, len(te), 16384)]).cpu().numpy()


FAMILIES = dict(gbdt=fam_gbdt, xgb=fam_xgb, cat=fam_cat, linear=fam_linear, knn=fam_knn, ert=fam_ert, rf=fam_rf,
                rgf=fam_rgf, ffm=fam_ffm, nn=fam_nn)


def run_family(name, Xtr, ytr, gtr, Xte, cols, dev):
    """Return {status, seconds[, scores]}; a missing package or an error is reported, never raised."""
    f = FAMILIES.get(name)
    if f is None:
        return dict(status="missing: unknown family")
    t = time.time()
    try:
        sc = np.asarray(f(Xtr, ytr, gtr, Xte, cols, dev), float)
    except ImportError as e:
        return dict(status=f"missing: {e.name or e}")
    except Exception as e:  # noqa: BLE001  (one family's failure must not stop the others)
        return dict(status=f"failed: {type(e).__name__}: {str(e)[:200]}", seconds=round(time.time() - t, 1))
    if sc.shape != (len(Xte),) or not np.isfinite(sc).all():
        return dict(status="failed: bad scores", seconds=round(time.time() - t, 1))
    return dict(status="ok", seconds=round(time.time() - t, 1), scores=sc)


def snap_lists(E, tag, rows):
    """Return ({TAG_cNN: {(set, mol): keys}}, cells) from own/TAG@SET/snap_cNN.csv (see the module text)."""
    by_set = {}
    for s in sorted({r[0] for r in rows}):
        files = {int(p.stem.split("_c")[1]): p for p in (E.OWN / f"{tag}@{s}").glob("snap_c*.csv")}
        if not files:
            raise SystemExit(f"no snapshots of {tag}@{s}")
        by_set[s] = files
    cells = sorted(set().union(*[set(f) for f in by_set.values()]))
    out = {f"{tag}_c{c}": {} for c in cells}
    for s, files in by_set.items():
        mols = [r[1] for r in rows if r[0] == s]
        cache = {}
        for c in cells:
            c0 = last_at_or_before(sorted(files), c)
            if c0 not in cache:
                cache[c0] = E.key_lists(files[c0], mols)
            out[f"{tag}_c{c}"].update({(s, m): cache[c0].get(m, []) for m in mols})
    return out, cells


def permute_within(y, gid, mask, seed=0):
    """Return a copy of y where, among the rows of mask, each molecule's labels are shuffled among its own rows."""
    y = np.array(y, copy=True)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask)
    order = np.argsort(gid[idx], kind="stable")
    idx = idx[order]
    bounds = np.flatnonzero(np.diff(gid[idx])) + 1
    for g in np.split(idx, bounds):
        if len(g) > 1:
            y[g] = y[rng.permutation(g)]
    return y


def main(argv=None):
    """Write the numbers."""
    a = sys.argv[1:] if argv is None else argv
    out_path, pool = Path(a[0]), [x for x in a[1].split(",") if x]
    opt = dict((x[2:].split("=", 1) if "=" in x else (x[2:], "1")) for x in a[2:] if x.startswith("--"))
    base, report = opt.get("base", "n523snapP5"), opt.get("report", "n523snap")
    fams = opt.get("families", ",".join(FAMILIES)).split(",")
    dev = "cpu"
    if opt.get("gpu"):
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    sys.path[:0] = ["exp/2026-12-03", "exp/2026-12-04"]
    import fuse2 as F2  # noqa: PLC0415  (DL-BoxII only)
    import sameenv as E  # noqa: PLC0415
    import varfuse as VF  # noqa: PLC0415
    from casmi.lab import chem  # noqa: PLC0415
    named = list(dict.fromkeys(pool + [base, report]))
    rows, lists = VF.load(named)
    names = list(named)
    cells = []
    if opt.get("snaps"):  # TAG[:C1+C2...],TAG2[:...]: every TAG's stage snapshots (only the cells given, when given)
        for spec in opt["snaps"].split(","):
            tag, _, only = spec.partition(":")
            extra, cs = snap_lists(E, tag, rows)
            if only:
                keep = {int(x) for x in only.split("+")}
                extra = {k: v for k, v in extra.items() if int(k.rsplit("_c", 1)[1]) in keep}
                cs = [c for c in cs if c in keep]
            lists.update(extra)
            names += list(extra)
            cells = cells or cs  # the first tag's cells are the notebook's (tools/mfnb.py)
    d = build(rows, lists, names, base)
    half = np.array([chem.half(r[3]) for r in rows])
    if opt.get("loso"):  # 12-08 H-MFLOSO: learn the other sets (both halves), judge every molecule of this set
        half = np.array([1 if r[0] == opt["loso"] else 0 for r in rows])
        assert half.sum() > 0, f"no rows of the set {opt['loso']}"
    if opt.get("swap"):  # 12-08: the other fold (train on the hold half, judge on the tune half): a robustness check only
        half = 1 - half
    tr = half[d["gid"]] == 0
    te = ~tr
    if opt.get("train-all"):  # 12-08 H-MFSIZE: the final model learns every molecule (tune and hold); the hold rows stay
        tr = np.ones_like(tr)  # as the notebook's reference rows only: every number judged on them below is in-sample
        res_note = "in-sample: --train-all learns the hold half too; these numbers are not CV"
    else:
        res_note = ""
    if opt.get("train-frac"):  # 12-08: a learning-curve point: train on a share of the training molecules (by a hash)
        import zlib
        frac = float(opt["train-frac"])
        keep_row = np.array([zlib.crc32(f"mftf{r[3]}".encode()) % 1000 < frac * 1000 for r in rows])
        tr = tr & keep_row[d["gid"]]
    hold = [r for r, h in zip(rows, half, strict=True) if h == 1]
    gte, kte, bte = d["gid"][te], [k for k, t in zip(d["keys"], te, strict=True) if t], d["brank"][te]
    if opt.get("perm"):  # 12-08 H-MFPERM: a leak check: the answer moved to a random candidate of the same molecule (training only)
        d = dict(d, y=permute_within(d["y"], d["gid"], tr, seed=int(opt["perm"])))
    res = dict(pool=pool, snaps=opt.get("snaps"), cells=cells, names=names, base=base, report=report, device=dev,
               rows=len(rows), hold=len(hold), candidates=int(len(d["y"])), train_rows=int(tr.sum()),
               features=len(d["cols"]), answer_in_pool=round(float(d["y"].sum() / len(rows)), 4), families={},
               note=res_note)

    def judge(lst):
        c = F2.compare(lst, lists[base], hold)
        return dict(hold_vs_base=c, hold_vs_report=F2.compare(lst, lists[report], hold),
                    first_moves=VF.first_moves(lst, lists[base], hold),
                    pass_=dict(a=c["diff"] > 2 * c["se"],
                               b=all(x["diff"] >= -2 * x["se"] for x in c["sets"].values())))

    scores = {}
    for f in fams:
        st = run_family(f, d["X"][tr], d["y"][tr], d["gid"][tr], d["X"][te], d["cols"], dev)
        if "scores" in st:
            scores[f] = st.pop("scores")
            st |= judge(to_lists(rows, gte, kte, scores[f], bte))
        res["families"][f] = st
        out_path.write_text(json.dumps(res, indent=1))
        print(f, st.get("status"), st.get("seconds"), (st.get("hold_vs_base") or {}).get("diff"), flush=True)
    if scores:
        ens = judge(to_lists(rows, gte, kte, zmean(list(scores.values()), gte), bte))
        ens["members"] = sorted(scores)
        if opt.get("p5"):  # 12-08: the submission keeps P5's candidates (CV never has their answers, Public does: EXP-146)
            el = to_lists(rows, gte, kte, zmean(list(scores.values()), gte), bte)
            rl = {(r[0], r[1]): reinsert(lists[report].get((r[0], r[1]), []), lists[base].get((r[0], r[1]), []),
                                         el.get((r[0], r[1]), [])) for r in hold}
            c = F2.compare(rl, lists[report], hold)
            if opt.get("save-lists"):  # for the diagnostics (exp/2026-12-08/mfpop.py); keys only
                j = lambda L: {f"{r[0]}|{r[1]}": L.get((r[0], r[1]), []) for r in hold}  # noqa: E731
                Path(opt["save-lists"]).write_text(json.dumps(dict(hold=hold, ens=j(el), ens_p5=j(rl), report=j(lists[report]),
                                                                   base=j(lists[base]))))
            ens["p5_kept_vs_report"] = dict(c, first_moves=VF.first_moves(rl, lists[report], hold),
                                            pass_=dict(a=c["diff"] > 2 * c["se"],
                                                       b=all(x["diff"] >= -2 * x["se"] for x in c["sets"].values())))
        ens["pass_"]["both"] = bool(ens["pass_"]["a"] and ens["pass_"]["b"])
        res["ensemble"] = ens
    if opt.get("save-train") and len(scores) == len(fams):
        # 12-08: the notebook's bundle (tools/mfnb.py): the training table (the tune half, as trained here) and, as the
        # reference the notebook checks its own environment against, the hold half's features and this run's ensemble z
        np.savez_compressed(opt["save-train"], X=d["X"][tr], y=d["y"][tr], gid=d["gid"][tr], cols=np.array(d["cols"]),
                            names=np.array(names), cells=np.array(cells, np.int64), base=base, report=report,
                            tag=opt.get("snaps", ""), families=np.array(fams), Xh=d["X"][te], gh=gte, bh=bte,
                            zh=zmean(list(scores.values()), gte), device=dev)
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res.get("ensemble", {}), indent=1))


if __name__ == "__main__":
    main()
