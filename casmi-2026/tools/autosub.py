#!/usr/bin/env python3
"""CASMI /pub (11-16, user: 「何としてでも、casmi版のコマンドpubを行えるように実装してください。」; the same permission as NTL's /pub, user
11-16 「NTL と同じ権限で」): submit public notebooks whose Public beats my best Public by >= --margin and that I have not submitted yet, as
they are (`competitions submit -k <author>/<slug> -v <current version> -f submission.csv`: no copy, no run on my side).
- Scores (--source): "codetab" (default since 11-16, user: 「Code タブのスコアを使う方式にしてください。」) = the Code tab's own listing
  (the call of NTL's tools/autosub.py; competition id 143318 from the official API); "title" = the official API's score-ordered list (kaggle kernels list --sort-by scoreDescending) with the score
  the author writes in the title (tools/pubsel.title_score; a claim, so a slot can be lost on a false title); "codetab" = the Code tab's
  own listing (the call of NTL's tools/autosub.py; competition id 143318 from the official API). 11-16: the session's permission check
  refused the codetab call, so it is used only once the user allows it.
- Never a notebook whose inputs I cannot see (private or deleted: the rerun would fail), never two notebooks with the same code in one run.
- Slots: 5 per UTC day minus all of the day's submissions (the user also submits by hand) minus --keep.
Decisions: tools/pubsel.py (tests/test_pubsel.py). Network and Kaggle: here. Runs in Docker (tools/dock.sh run / casmi-runtime).
  autosub.py            # list only
  autosub.py --submit   # submit the candidates, best first, while the day's slots last"""

import argparse, hashlib, json, math, os, re, subprocess, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path
import requests
from kaggle.api.kaggle_api_extended import KaggleApi

sys.path.insert(0, str(Path(__file__).parent))
import pubsel as P

COMP, COMP_ID, ME = (
    "enveda-CASMI26-molecule-id-mass-spectra",
    143318,
    "ikeda0516",
)
KAGGLE = os.environ.get(
    "CASMI_KAGGLE", "/home/yuma/ntl_venv/bin/kaggle"
)  # 11-28: DL-BoxII (tools/dlbox_autopilot.py) passes ~/kaggle_venv/bin/kaggle


UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"


def public_notebooks(
    n,
):  # what the Code tab shows with sortBy=scoreDescending&excludeNonAccessedDatasources=true
    # 11-16: since 11-14 a bare "Mozilla/5.0" user agent gets 404 from the page and from this call; browser-like headers get the listing
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    s.get(f"https://www.kaggle.com/competitions/{COMP}/code", timeout=60)
    body = {
        "kernelFilterCriteria": {
            "search": "",
            "listRequest": {
                "competitionId": COMP_ID,
                "sortBy": "SCORE_DESCENDING",
                "pageSize": n,
                "group": "EVERYONE",
                "page": 1,
                "excludeNonAccessedDatasources": True,
            },
        },
        "detailFilterCriteria": {
            "deletedAccessBehavior": "RETURN_NOTHING",
            "unauthorizedAccessBehavior": "RETURN_NOTHING",
            "excludeResultsFilesOutputs": True,
            "wantOutputFiles": False,
            "kernelIds": [],
            "outputFileTypes": [],
            "includeInvalidDataSources": False,
        },
        "readMask": "pinnedKernels",
    }
    r = s.post(
        "https://www.kaggle.com/api/i/kernels.KernelsService/ListKernels",
        json=body,
        timeout=60,
        headers={
            "x-xsrf-token": s.cookies.get("XSRF-TOKEN") or "",
            "content-type": "application/json",
            "accept": "application/json",
            "origin": "https://www.kaggle.com",
            "referer": f"https://www.kaggle.com/competitions/{COMP}/code",
        },
    )
    r.raise_for_status()
    return [
        dict(
            ref=k["scriptUrl"].removeprefix("/code/"),
            title=k["title"],
            score=k.get("bestPublicScore"),
            kid=k.get("id"),  # 12-07: for the version history (choose_version)
            run=k.get("scriptVersionId"),  # the run the Code tab lists
        )
        for k in r.json().get("kernels", [])
    ]


def kernel_versions(ref, kid):
    """12-07: the notebook's version history as its page shows it (newest first): items with version.versionNumber and run.id/status"""
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    s.get(f"https://www.kaggle.com/code/{ref}", timeout=60)
    r = s.post(
        "https://www.kaggle.com/api/i/kernels.KernelsService/ListKernelVersions",
        json={"kernelId": int(kid)},
        timeout=60,
        headers={
            "x-xsrf-token": s.cookies.get("XSRF-TOKEN") or "",
            "content-type": "application/json",
            "accept": "application/json",
            "origin": "https://www.kaggle.com",
            "referer": f"https://www.kaggle.com/code/{ref}",
        },
    )
    r.raise_for_status()
    return r.json().get("items", [])


TOL = 0.0005 + 1e-9  # the Code tab shows 3 decimals
TIE_LOOKUPS = 5  # finished versions asked for a tie when the best version's run has not finished
YOUNG_H = 24  # an unfinished best run is tried (not verified) this long after it was created, then skipped
PENDING = (None, "", "QUEUED", "RUNNING", "NEW_SCRIPT")  # run states that can still finish


def _vnum(it):
    """a history item's version number (> 0), else None"""
    try:
        v = int((it.get("version") or {}).get("versionNumber"))
    except (TypeError, ValueError, AttributeError):
        return None
    return v if v > 0 else None


def _finite(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def pick_version(items, run_id=None):
    """12-07: with the run the Code tab lists (= the newest finished version, 60 notebooks checked): its version if that run finished,
    else None; without it: the newest finished version, else None. Ids are compared as text; odd items are ignored."""
    done = []
    for it in items or []:
        v, run = _vnum(it), (it.get("run") or {}) if isinstance(it, dict) else {}
        if v is not None and run.get("status") == "COMPLETE":
            done.append((v, str(run.get("id"))))
    if run_id is not None:
        return next((v for v, rid in done if rid == str(run_id)), None)
    return max(v for v, _ in done) if done else None


def view_model(ref, version=None):
    """12-07: the notebook's public view model (what its page loads without a login). bestSubmissionScore = {scoreFormatted,
    kernelVersionNumber, kernelSessionUrl} names the version that holds the notebook's best Public score (the Code tab's number);
    submission = {sourceScriptVersionId, scoreFormatted} is the shown version's own score (of `version` when given)."""
    u, slug = ref.split("/")
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    s.get(f"https://www.kaggle.com/code/{ref}", timeout=60)
    body = {"authorUserName": u, "kernelSlug": slug, "kernelVersionId": 0}
    if version:
        body["versionNumber"] = int(version)
    r = s.post(
        "https://www.kaggle.com/api/i/kernels.LegacyKernelsService/GetKernelViewModel",
        json=body,
        timeout=60,
        headers={
            "x-xsrf-token": s.cookies.get("XSRF-TOKEN") or "",
            "content-type": "application/json",
            "accept": "application/json",
            "origin": "https://www.kaggle.com",
            "referer": f"https://www.kaggle.com/code/{ref}",
        },
    )
    r.raise_for_status()
    return r.json()


def best_version(vm):
    """12-07: (version number > 0, finite score) of the notebook's best Public score in its view model; None where not given"""
    b = vm.get("bestSubmissionScore") or {}
    try:
        v = int(b.get("kernelVersionNumber"))
    except (TypeError, ValueError):
        v = None
    return (v if v and v > 0 else None), _finite(b.get("scoreFormatted"))


def session_run(vm):
    """12-07: (path, scriptVersionId) of the best run's url in the view model, e.g. ("/code/a/b", "379153727")"""
    u = (vm.get("bestSubmissionScore") or {}).get("kernelSessionUrl") or ""
    if not u:
        return None, None
    path, _, q = u.partition("?")
    rid = None
    for part in q.split("&"):
        key, _, val = part.partition("=")
        if key == "scriptVersionId" and val:
            rid = val
    return path, rid


def shown_version(vm):
    """12-07: (run id as text, finite score) of the shown version's own submission in the view model"""
    sub = vm.get("submission") or {}
    rid = sub.get("sourceScriptVersionId")
    return (str(rid) if rid is not None else None), _finite(sub.get("scoreFormatted"))


def _age_h(run, now):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", str((run or {}).get("dateCreated") or ""))
    if not m:
        return None
    d = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return (now - d).total_seconds() / 3600


def pub_alert(msg, key, root=None, now=None):
    """12-07: one line in logs/ALERT per key and UTC day (the session's watch reads it)"""
    root = Path(root) if root else Path(__file__).resolve().parents[1] / "logs"
    now = now or datetime.now(timezone.utc)
    mark = root / "pub_runs" / f"alert_{key}_{now:%Y%m%d}"
    if mark.exists():
        return
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.touch()
    with open(root / "ALERT", "a") as f:
        f.write(f"{now.astimezone():%m-%d %H:%M} autosub: {msg}\n")


def choose_version(k, history, current, log=print, view=None, alert=None, now=None):
    """12-07: (version, verified) for `competitions submit -v`; (None, False) = skip the notebook in this window.
    The version that holds the Code tab's number, from the notebook's view model (user 12-07: 「どうにかして残る限界を直してください。」):
    - dennis6886/casmi26-parent-spectrum-reranking (12-01): listed at 0.515 = v5; /pub submitted the newest finished v7 (0.497).
    - mizeroluckygall/casmi26-e160-0-526-nb12-analog-channel: the best v5 (0.527) had no finished run; the newest finished v4: 0.138.
    Never the newest finished version on a guess (2nd review): no view, or no best in it, skips with an ALERT, unless the shown
    (= listed) version's own score is the Code tab's number. Skipped too: a best now below the Code tab's number, a best run of
    another notebook (url path or run id), a best run that ended without finishing (ERROR/CANCEL) or is missing from the history.
    An unfinished best run: a finished version with the same score (a tie, at most TIE_LOOKUPS asked) is used verified; else the best
    is tried not verified while its run is younger than YOUNG_H hours (a refusal costs no slot and is not remembered), then skipped.
    Verified = its run was seen finished (a "no output file" refusal is remembered only then). The "title" source (no kernel id) keeps
    the old rule (the current version). Known gap: has_submission, meta_problem and code_hash look at the default version."""
    ref = k["ref"]
    if not k.get("kid"):
        return current(ref), False
    alert = alert or log
    now = now or datetime.now(timezone.utc)
    try:
        vm = view(ref)
    except Exception as e:
        alert(f"the notebook's view failed ({type(e).__name__}: {str(e)[:80]}); skipped: {ref}")
        return None, False
    bv, bsc = best_version(vm)
    if bv is None or bsc is None:
        srun, ssc = shown_version(vm)
        if (
            srun is not None
            and srun == str(k.get("run"))
            and ssc is not None
            and k.get("score") is not None
            and abs(ssc - k["score"]) <= TOL
        ):
            try:
                v = pick_version(history(ref, k["kid"]), k["run"])
            except Exception as e:
                log(f"the version history failed ({type(e).__name__}); skipped: {ref}")
                return None, False
            if v is not None:
                return v, True
        alert(f"no best version in the notebook's view (the page changed?); skipped: {ref}")
        return None, False
    if k.get("score") is not None and bsc < k["score"] - TOL:
        log(f"the notebook's best is now {bsc} (v{bv}), below the Code tab's {k['score']}; skipped: {ref}")
        return None, False
    path, rid = session_run(vm)
    if path is not None and path.lower() != f"/code/{ref}".lower():
        alert(f"the view's best run belongs to {path}, not /code/{ref}; skipped")
        return None, False
    try:
        items = history(ref, k["kid"])
    except Exception as e:
        log(f"the version history failed ({type(e).__name__}); v{bv} holds the best score, used (not verified): {ref}")
        return bv, False
    it = next((x for x in items or [] if isinstance(x, dict) and _vnum(x) == bv), None)
    if it is None:
        log(f"v{bv} holds the best score but is not in the version history; skipped: {ref}")
        return None, False
    run = it.get("run") or {}
    if rid is not None and str(run.get("id")) != rid:
        alert(f"the view's best run {rid} is not v{bv}'s run {run.get('id')}; skipped: {ref}")
        return None, False
    st = run.get("status")
    if st == "COMPLETE":
        return bv, True
    if st not in PENDING:
        log(f"v{bv} holds the best score but its run ended {st}; skipped: {ref}")
        return None, False
    done = sorted(
        {
            v
            for x in items or []
            if isinstance(x, dict)
            and (v := _vnum(x)) is not None
            and (x.get("run") or {}).get("status") == "COMPLETE"
        },
        reverse=True,
    )
    for v in done[:TIE_LOOKUPS]:
        try:
            _, sc = shown_version(view(ref, v))
        except Exception:
            continue
        if sc is not None and abs(sc - bsc) <= 1e-9:
            log(f"v{bv} holds the best score but has not finished; v{v} has the same score and finished, used: {ref}")
            return v, True
    age = _age_h(run, now)
    if age is None or age > YOUNG_H:
        log(f"v{bv} holds the best score; its run has not finished after {age if age is None else round(age, 1)} h (stale), skipped: {ref}")
        return None, False
    log(f"v{bv} holds the best score; its run is not shown finished, tried (not verified): {ref}")
    return bv, False


def remember_refusal(why, verified):
    """12-07 review: "no output file" is remembered only for a version whose run was seen finished (a run refused while it was still going
    gets another try once it finishes; a refusal costs no slot). The notebook's own settings (non-versioned datasets) always."""
    if not why:
        return False
    return verified or why != "no output file"


def as_dict(s):
    return dict(
        url=s.url,
        description=s.description,
        status=str(s.status),
        public_score=s.public_score,
        date=s.date,
    )


def code_hash(
    ref,
):  # sha256 of the notebook's code cells (pulled as text into a fresh temp dir, never executed)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(
            [KAGGLE, "kernels", "pull", ref, "-p", d],
            capture_output=True,
            text=True,
            timeout=300,
        )
        src = ""
        for f in sorted(Path(d).glob("*")):
            if f.suffix == ".ipynb":
                src += "".join(
                    "".join(c.get("source", ""))
                    for c in json.loads(f.read_text()).get("cells", [])
                    if c.get("cell_type") == "code"
                )
            elif f.suffix == ".py":
                src += f.read_text()
        return hashlib.sha256(src.encode()).hexdigest() if src else None


def meta_problem(
    ref,
):  # 11-16 (review): from the kernel metadata: hidden inputs (private or deleted: the rerun would fail), another
    with tempfile.TemporaryDirectory() as d:  # competition, internet on
        subprocess.run(
            [KAGGLE, "kernels", "pull", ref, "-p", d, "-m"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        try:
            m = json.loads((Path(d) / "kernel-metadata.json").read_text())
        except (OSError, ValueError):
            return "no metadata"
        hid = " ".join(
            f"{k} {n}"
            for k in ("dataset_sources", "kernel_sources", "model_sources")
            if (n := sum(1 for x in m.get(k) or [] if not x))
        )
        if hid:
            return f"an input I cannot see: {hid}"
        if COMP not in [
            str(x).split("/")[-1] for x in m.get("competition_sources") or []
        ]:
            return f"not attached to {COMP}: {m.get('competition_sources')}"
        if m.get("enable_internet"):
            return "internet on"
        return ""


def version(api, ref):  # current version number (code competitions need -v)
    from kaggle.api.kaggle_api_extended import ApiGetKernelRequest

    with api.build_kaggle_client() as kg:
        r = ApiGetKernelRequest()
        r.user_name, r.kernel_slug = ref.split("/")
        return kg.kernels.kernels_api_client.get_kernel(
            r
        ).metadata.current_version_number


def api_refusal(ref, v, msg):
    """the response body of a refused code submission (the CLI prints only '400 Bad Request'); None when this retry went through"""
    try:
        api = KaggleApi()
        api.authenticate()
        api.competition_submit_code(
            file_name="submission.csv",
            message=msg,
            competition=COMP,
            kernel=ref,
            kernel_version=v,
        )
        return None
    except Exception as e:
        r = getattr(e, "response", None)
        return r.text if r is not None else ""


def has_submission(api, ref, sleep=2.0, max_pages=400, _sleep=None):
    """11-17: is there a top-level submission.csv among the notebook's outputs? Every page is read (the 0.495 notebook has 23,094 output
    files and submission.csv was on page 116 of 200; reading only the first page skipped it twice). 429 answers are retried with a pause."""
    import time

    zz = _sleep or time.sleep
    tok = None
    for _ in range(max_pages):
        for t in range(6):
            try:
                r = api.kernels_list_files(ref, page_token=tok, page_size=200)
                break
            except Exception as e:
                if "429" not in str(e) or t == 5:
                    raise
                zz(30 * (t + 1))
        if any(
            f.name == "submission.csv"
            for f in (getattr(r, "files", None) or [])
        ):
            return True
        tok = getattr(r, "next_page_token", None)
        if not tok:
            return False
        zz(sleep)
    raise RuntimeError(f"more than {max_pages} pages of output files")


REFUSED = Path(__file__).resolve().parents[1] / "logs/pub_refused.tsv"


def refusal_reason(
    text,
):  # 11-19: a refusal that retrying cannot fix (the notebook's own settings), else ""
    if "non-versioned datasets" in text:
        return "non-versioned datasets"
    # 12-05: the version's output holds no submission file; a new version may
    if "Did not find provided Notebook Output File" in text:
        return "no output file"
    return ""


def refused(ref, v, path=REFUSED):
    p = Path(path)
    return p.exists() and any(
        l.split("\t")[:2] == [ref, str(v)] for l in p.read_text().splitlines()
    )


def remember_refused(ref, v, why, path=REFUSED):
    with open(path, "a") as f:
        f.write(f"{ref}\t{v}\t{why}\n")


def my_subs(api):
    return [
        as_dict(s) for s in api.competition_submissions(COMP, page_size=500)
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--margin", type=float, default=0.001)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--keep", type=int, default=0)
    ap.add_argument(
        "--source", choices=("title", "codetab"), default="codetab"
    )
    a = ap.parse_args()
    api = KaggleApi()
    api.authenticate()
    subs = my_subs(api)
    if a.source == "codetab":
        try:
            ks = public_notebooks(a.top)
        except Exception as e:
            print(
                f"the Code-tab listing failed ({type(e).__name__}: {str(e)[:120]})"
            )
            return 1
    else:
        ks = [
            dict(ref=k.ref, title=k.title, score=P.title_score(k.title))
            for k in api.kernels_list(
                competition=COMP, sort_by="scoreDescending", page_size=a.top
            )
        ]
    best, thr, cands = P.candidates(ks, subs, ME, a.margin, today=P.utc_today())
    left, used = P.slots_left(subs, P.utc_today(), a.keep)
    print(
        f"my best Public {best:.3f} -> threshold {thr:.3f} | submissions today (UTC {P.utc_today()}) {used}/5, slots left {left} | scores from {a.source}"
    )
    for k in ks[:15]:
        flag = (
            "CAND"
            if k in cands
            else ("sub" if P.submitted(k["ref"], k["score"], subs, ME) else "")
        )
        print(
            f"  {k['score'] if k['score'] is not None else '-':>6} {flag:4s} {k['ref']} | {k['title']}"
        )
    if not a.submit:
        return 0
    seen, errors = set(), 0
    for k in cands:
        # 11-16 (review): one run submits only what still beats the best after its own submissions (no 0.494 after a 0.495), the slots are
        # counted again right before each submit (the user also submits by hand), and one bad candidate does not stop the others
        if k["score"] < thr:
            print("below the raised threshold now:", k["ref"], k["score"])
            continue
        try:
            subs = my_subs(api)
            left, used = P.slots_left(subs, P.utc_today(), a.keep)
            if left <= 0:
                print(
                    "daily cap reached; not submitted:", k["ref"], k["score"]
                )
                continue
            v, verified = choose_version(
                k,
                kernel_versions,
                lambda r: version(api, r),
                view=view_model,
                alert=lambda m: (print(m), pub_alert(m, "version")),
            )
            if v is None:
                continue
            if P.submitted_version(k["ref"], v, subs):
                print(f"version {v} submitted before, skipped:", k["ref"])
                continue
            if refused(k["ref"], v):
                print(
                    f"version {v} refused by Kaggle before (logs/pub_refused.tsv), skipped:",
                    k["ref"],
                )
                continue
            h = code_hash(k["ref"])
            if h and h in seen:
                print(
                    "same code as a notebook submitted in this run, skipped:",
                    k["ref"],
                )
                continue
            bad = meta_problem(k["ref"])
            if bad:
                print("skipped:", k["ref"], bad)
                continue
            if not has_submission(api, k["ref"]):
                print("no submission.csv among the outputs:", k["ref"])
                continue
            msg = f"Notebook {k['title']} (pub {k['ref']} v{v}, public {k['score']:.3f})"
            subs = my_subs(
                api
            )  # 11-28 (review): the checks above take minutes and another /pub may run
            if P.submitted_version(k["ref"], v, subs) or P.submitted_on(
                k["ref"], subs, ME, P.utc_today()
            ):  # 12-07 review: the user may submit it by hand meanwhile
                print(f"version {v} submitted meanwhile, skipped:", k["ref"])
                continue
            thr = max(
                thr, P.candidates(ks, subs, ME, a.margin, today=P.utc_today())[1]
            )  # 11-28 (2nd review): another /pub may have raised my best meanwhile
            if k["score"] < thr:
                print(
                    "below the threshold raised meanwhile:",
                    k["ref"],
                    k["score"],
                )
                continue
            if P.slots_left(subs, P.utc_today(), a.keep)[0] <= 0:
                print("daily cap reached meanwhile; not submitted:", k["ref"])
                continue
            r = subprocess.run(
                [
                    KAGGLE,
                    "competitions",
                    "submit",
                    COMP,
                    "-k",
                    k["ref"],
                    "-v",
                    str(v),
                    "-f",
                    "submission.csv",
                    "-m",
                    msg,
                ],
                capture_output=True,
                text=True,
                timeout=600,
            )
            out = "\n".join(
                x
                for x in (r.stdout + r.stderr).splitlines()
                if "outdated `kaggle` version" not in x
            ).strip()  # 11-17: the line with the CLI's
            # version warning was dropped by pub_12h.sh's `grep -v Warning`, and with it the SUBMITTED line
            if r.returncode or "rror" in out:
                body = ""  # only a 400 refusal is retried, and only if nothing went in meanwhile
                if (
                    not refusal_reason(out)
                    and r.returncode
                    and re.search(
                        r"\b400\b.{0,40}(Bad Request|Client Error)", out
                    )
                ):
                    subs = my_subs(api)
                    if P.submitted_version(k["ref"], v, subs):
                        seen.add(h)
                        thr = round(k["score"] + a.margin, 6)
                        print(
                            "SUBMITTED (listed after the CLI error)",
                            k["ref"],
                            f"v{v}",
                        )
                        continue
                    if P.slots_left(subs, P.utc_today(), a.keep)[0] > 0:
                        body = api_refusal(k["ref"], v, msg)
                        if body == "" and P.submitted_version(
                            k["ref"], v, my_subs(api)
                        ):
                            body = (
                                None  # an error after the server accepted it
                            )
                if body is None:
                    seen.add(h)
                    thr = round(k["score"] + a.margin, 6)
                    print(
                        "SUBMITTED",
                        k["ref"],
                        f"v{v}",
                        k["score"],
                        "| (API retry)",
                    )
                    continue
                why = refusal_reason(out) or refusal_reason(body)
                if why and not remember_refusal(why, verified):
                    print(
                        f"refused by Kaggle ({why}) for a version not seen finished; tried again later:",
                        k["ref"],
                        f"v{v}",
                    )
                    continue
                if why:
                    remember_refused(k["ref"], v, why)
                    print(
                        f"refused by Kaggle ({why}), remembered and skipped:",
                        k["ref"],
                        f"v{v}",
                    )
                    continue
                print("submit failed:", k["ref"], out[-400:])
                errors += 1
                continue
            seen.add(h)
            thr = round(k["score"] + a.margin, 6)
            print("SUBMITTED", k["ref"], f"v{v}", k["score"], "|", out[-200:])
        except Exception as e:
            errors += 1
            print(f"error on {k['ref']}: {type(e).__name__}: {str(e)[:200]}")
    return 2 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
