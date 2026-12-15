#!/usr/bin/env python3
"""11-27 H-AUTOLAB (PLAN.md): the read-only data pack that agent-written experiment code reads inside the keyless GPU box on DL-BoxII
($B/in/agentpack, mounted at /kaggle/input/agentpack), and a small sample of it in the repo (research/agentpack_sample) for the
unattended research run to develop and CPU-test its code against.
  sets/<set>/candidates.parquet  the 0.505 chain's final candidates per CV molecule (<= 25) with every evidence column the chain keeps
                                 (work/chain/ev/w505_<set>), final_rank from the chain's submission; TRAIN sets (cv2a, cv2b) also carry
                                 label (1 = the answer) and group (A1 / A2 / C3); EVAL sets carry NO answer information.
  sets/<set>/queries.parquet     the set's query spectra (copied on DL-BoxII from $B/in/<set>_comp/test.parquet; same columns as the
                                 competition's test.parquet)
  README.md                      the contract (this file's README text)
usage: agentpack.py build   (local: candidates + README + sample + id map)   then on DL-BoxII: agentpack.py queries MAP (the query files)
11-27 (review fix, critical): CV molecule ids are md5(salt|answer key|n) with public salts, so they would give the answers away. The pack
carries OPAQUE ids: q_ + HMAC-SHA256(secret key, set|id)[:12]; the key ($AGENTLAB_HOME/.idkey) and the map ($AGENTLAB_HOME/idmap.parquet)
stay on the keyed side (never mounted into a box or the research container; the map goes to DL-BoxII only for the query step and is
deleted there). Spectrum ids become random s_ ids. The repo sample holds TRAIN-set molecules only (its "eval" sets are other train
molecules without labels).
Tests: tests/test_agentpack.py"""

import hashlib, hmac, json, os, secrets, shutil, sys
import numpy as np, pandas as pd

C = os.environ.get("CASMI_CHAIN", "/home/yuma/kg/casmi/work/chain")
OUT = os.environ.get("AGENTPACK_OUT", "/home/yuma/kg/casmi/work/agentpack")
SAMPLE = os.environ.get(
    "AGENTPACK_SAMPLE",
    "/mnt/c/Users/xlq/large/kg/casmi/research/agentpack_sample",
)
TRAIN_SETS = ("cv2a", "cv2b")
EVAL_SETS = (
    "np3",
    "np2b2f",
    "nk2f",
    "cv2a_lf3",
    "cv2b_lf3",
    "b1n",
)  # 11-28: nk2f (H-NK2), the leak-free cv2 and b1n (H-CONTRAST-V3)
HOME = os.environ.get("AGENTLAB_HOME", "/home/yuma/kg/casmi/agentlab")


def idkey():
    p = f"{HOME}/.idkey"
    if not os.path.exists(p):
        os.makedirs(HOME, exist_ok=True)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, secrets.token_bytes(32))
        os.close(fd)
    return open(p, "rb").read()


def opaque(key, S, m):
    return (
        "q_"
        + hmac.new(key, f"{S}|{m}".encode(), hashlib.sha256).hexdigest()[:12]
    )


ANS = {
    "cv2a": "cv2a",
    "cv2b": "cv2b",
    "np3": "np3",
    "np2b2f": "np2b2",
    "nk2f": "nk2f",
    "b1nf": "b1nf",
    "b1n": "b1n",
    "cv2a_lf3": "cv2a",
    "cv2b_lf3": "cv2b",
}
# 11-28: a pack set can come from another chain run of a CV set: name -> (chain tag of work/chain/ev/w<TAG>_<SET>, sub_<TAG>_<SET>.csv; CV set)
SRC = {"cv2a_lf3": ("505lf3", "cv2a"), "cv2b_lf3": ("505lf3", "cv2b")}


def src(S):
    return SRC.get(S, ("505", S))


README = """# agentpack (CASMI 2026, Trust CV experiments) -- read-only, mounted at /kaggle/input/agentpack

Your code runs inside a box: one GPU (device 0), NO network, the only writable places are /kaggle/working and /tmp, a time limit
(spec.json gpu_hours). Python: torch 2.11 (CUDA 12.6), numpy, pandas, pyarrow, scipy, scikit-learn, lightgbm, numba, rdkit 2026.03.3.
Not installed: torch_geometric, faiss, xgboost (write what you need in plain torch).

Inputs (molecule_id values are opaque q_... ids, consistent between a set's candidates and queries; spectrum_id values are opaque too)
- /kaggle/input/agentpack/sets/<set>/candidates.parquet   one row per (molecule_id, candidate) of the public 0.505 chain's final list:
    molecule_id, smiles, metric_key (official InChIKey-14 after tautomer normalisation), final_rank (1 = the chain's first;
    NaN = scored by the chain but not in its final 25),
    chain evidence: baseline_rank, main_rank, prefusion_rank, engine2_rank, pubchem_rank (0 = absent), library_max, ice, gl, proxy_gl,
    neural_ok, neural_cos, neural_fp, neural_score, neural_std, neural_score_public, n_spectra, n_adducts.
    TRAIN sets cv2a, cv2b also: label (1 = the true structure), group (A1 = class-1-like, A2 = class-2-like, C3 = not in any database).
    EVAL sets np3, np2b2f, nk2f, cv2a_lf3, cv2b_lf3, b1n (more may be added): no answer information at all. NOTE: cv2a_lf3 / cv2b_lf3 are the SAME
    molecules and spectra as the train sets cv2a / cv2b (only the chain's evidence differs: a leak-free chain run), so results on them are not
    independent of the train labels; they are used only to check that a method does not HURT where the chain is right.
- /kaggle/input/agentpack/sets/<set>/queries.parquet   the query MS/MS spectra of that set (columns of the competition test.parquet:
    molecule_id, spectrum_id, ms2_mzs, ms2_normalized_intensities, adduct, ionization_mode, instrument_type, precursor_mz, collision_energy_ev ...)
- /kaggle/input/comp/train.parquet (2.5 M spectra, 3 GB: read columns / row groups selectively) and /kaggle/input/comp/test.parquet (the
    visible example test: Bruker timsTOF, the hidden test's instrument).
IMPORTANT (11-28): the chain's real final list ALSO holds candidates its post-processing cells added after scoring (about 14 % of the
    25 slots, e.g. generated candidates); they are NOT in candidates.parquet. A list built from candidates.parquet alone drops them, and
    on these CV sets that alone raises MRR (np3 +0.024) without any model. The judge therefore also scores your list against "drop0" (the
    chain's scored candidates in final_rank order, unranked after) and in "keep" mode (your order of the scored candidates merged into
    the chain's list, the late candidates kept in place); a re-rank counts only if it beats drop0 by > 2 SE. Aim at the keep / drop0 gain.
Caveats: the cv2 sets' chain evidence is LEAKY (the chain's models saw those molecules); np3 / np2b2f are not in train (no leak) but their
spectra come from other instruments relabelled as timsTOF. Every natural-product answer in these sets is in the COCONUT/LOTUS tables.

Outputs (write ONLY these, under /kaggle/working/out/; anything else is ignored)
- rerank.parquet     columns molecule_id, set, smiles (';'-joined, at most 25, best first) for EVAL-set molecules you re-rank.
                     Judged against the chain on each eval set (paired reciprocal rank, molecule bootstrap SE).
- cvweights.parquet  columns molecule_id, set, w (>= 0) over CV molecules (any set): a re-weighting of the CV that should make it
                     predict the hidden test better. Judged by whether the weighted CV gets the direction of known Public outcomes right.
- notes.json         a small JSON object (<= 20 KB) with numbers you want recorded (e.g. validation metrics, timings).
Each file <= 50 MB. Print progress to stdout (kept, <= 200 MB).
"""


def final_rank(sub_path):
    s = pd.read_csv(sub_path)
    out = {}
    for m, v in zip(s.iloc[:, 0].astype(str), s.iloc[:, 1].fillna("")):
        for i, t in enumerate(
            [x.strip() for x in str(v).split(";") if x.strip()][:25]
        ):
            out.setdefault((m, t), i + 1)
    return out


def candidates(S):
    tg, ss = src(S)
    o = pd.read_parquet(f"{C}/ev/w{tg}_{ss}/neural_ours.parquet")
    p = pd.read_parquet(f"{C}/ev/w{tg}_{ss}/neural_public.parquet")
    assert len(o) == len(p) and (o.smiles.values == p.smiles.values).all(), S
    o = o.copy()
    o["molecule_id"] = o.molecule_id.astype(str)
    o["neural_score_public"] = p.neural_score.values
    fr = final_rank(f"{C}/sub_{tg}_{ss}.csv")
    o["final_rank"] = [
        fr.get((m, s), np.nan) for m, s in zip(o.molecule_id, o.smiles)
    ]
    a = pd.read_parquet(f"{C}/ans_{ANS[S]}.parquet")
    a["molecule_id"] = a.molecule_id.astype(str)
    if S in TRAIN_SETS:
        k = dict(zip(a.molecule_id, a.ik14c))
        g = dict(zip(a.molecule_id, a.set))
        o["label"] = (o.metric_key == o.molecule_id.map(k)).astype("int8")
        o["group"] = o.molecule_id.map(g)
    return o.sort_values(
        ["molecule_id", "final_rank"], kind="stable"
    ).reset_index(drop=True)


def build():
    key = idkey()
    rows = []
    shutil.rmtree(f"{SAMPLE}/sets", ignore_errors=True)
    for S in TRAIN_SETS + EVAL_SETS:
        d = f"{OUT}/sets/{S}"
        os.makedirs(d, exist_ok=True)
        t = candidates(S)
        ids = {m: opaque(key, S, m) for m in t.molecule_id.unique()}
        rows += [(S, m, q) for m, q in ids.items()]
        t["molecule_id"] = t.molecule_id.map(ids)
        t.to_parquet(f"{d}/candidates.parquet", index=False)
        print(
            S,
            len(t),
            "rows",
            t.molecule_id.nunique(),
            "molecules",
            "labels" if "label" in t else "no labels",
        )
        if (
            S in TRAIN_SETS
        ):  # the repo sample: train molecules only; the fake eval sets drop the labels
            keep = sorted(t.molecule_id.unique())
            sd = f"{SAMPLE}/sets/{S}"
            os.makedirs(sd, exist_ok=True)
            t[t.molecule_id.isin(keep[:15])].to_parquet(
                f"{sd}/candidates.parquet", index=False
            )
            for k, E in enumerate(
                EVAL_SETS
            ):  # each eval set's sample: 15 other train molecules of one train set
                if k % len(TRAIN_SETS) != TRAIN_SETS.index(S):
                    continue
                lo = 15 * (1 + k // len(TRAIN_SETS))
                ed = f"{SAMPLE}/sets/{E}"
                os.makedirs(ed, exist_ok=True)
                t[t.molecule_id.isin(keep[lo : lo + 15])].drop(
                    columns=["label", "group"]
                ).to_parquet(f"{ed}/candidates.parquet", index=False)
    pd.DataFrame(rows, columns=["set", "real_id", "opaque_id"]).to_parquet(
        f"{HOME}/idmap.parquet", index=False
    )
    for d in (OUT, SAMPLE):
        open(f"{d}/README.md", "w").write(README)
    json.dump(
        dict(train_sets=list(TRAIN_SETS), eval_sets=list(EVAL_SETS)),
        open(f"{OUT}/sets.json", "w"),
    )
    shutil.copy(f"{OUT}/sets.json", f"{SAMPLE}/sets.json")


def queries(mapfile, base="/var/tmp/casmi_base/in"):
    """DL-BoxII: the query spectra of each set with the opaque molecule ids of the map (real ids absent from the map are dropped) and
    random spectrum ids (a fresh salt, not kept)"""
    sets = json.load(open(f"{base}/agentpack/sets.json"))
    mp = pd.read_parquet(mapfile)
    salt = secrets.token_bytes(16)
    for S in sets["train_sets"] + sets["eval_sets"]:
        q = pd.read_parquet(f"{base}/{src(S)[1]}_comp/test.parquet")
        ids = dict(
            zip(mp[mp.set == S].real_id.astype(str), mp[mp.set == S].opaque_id)
        )
        q["molecule_id"] = q.molecule_id.astype(str).map(ids)
        q = q[q.molecule_id.notna()].copy()
        q["spectrum_id"] = [
            "s_" + hashlib.sha256(salt + str(x).encode()).hexdigest()[:12]
            for x in q.spectrum_id
        ]
        q.to_parquet(f"{base}/agentpack/sets/{S}/queries.parquet", index=False)
        print(S, len(q), "spectra")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else queries(sys.argv[2])
