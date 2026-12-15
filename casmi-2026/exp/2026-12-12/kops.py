"""Kaggle steps for the absence (12-11 22:56 plan in PLAN.md). Run inside the casmi container:
  tools/dock.sh run python kops.py push DIR [MAX_MIN=180]    push, retrying while 2 batch GPU sessions are busy
  tools/dock.sh run python kops.py status REF
  tools/dock.sh run python kops.py logs REF NEW_EMPTY_DIR      logs and submission.csv only
  tools/dock.sh run python kops.py slots                       today's (UTC) submissions and the slots left
  tools/dock.sh run python kops.py submit REF VERSION MSG      refuses when no slot is left today (UTC)
  tools/dock.sh run python kops.py log1 REF NEW_EMPTY_DIR      the main log only, with one request
  tools/dock.sh run python kops.py version REF                 the live version number
  tools/dock.sh run python kops.py subs [N]                    the last N submissions with scores
Every result is also appended to /home/yuma/kg/casmi/work/kops_state.jsonl (a reboot clears /tmp, 12-12)."""
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
STATE = Path("/home/yuma/kg/casmi/work/kops_state.jsonl")


def note(**kw):
    kw["at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with open(STATE, "a") as f:
        f.write(json.dumps(kw, ensure_ascii=False) + "\n")
    print(json.dumps(kw, ensure_ascii=False))


def api():
    a = KaggleApi()
    a.authenticate()
    return a


def today_subs(a):
    today = dt.datetime.now(dt.timezone.utc).date()
    subs = a.competition_submissions(COMP, page_size=50)
    out = []
    for s in subs:
        d = getattr(s, "date", None)
        if d is None:
            continue
        if isinstance(d, str):
            d = dt.datetime.fromisoformat(d.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        if d.astimezone(dt.timezone.utc).date() == today:
            out.append((str(d)[:19], str(getattr(s, "status", "")), getattr(s, "public_score", None), (getattr(s, "description", "") or "")[:60]))
    return today, out


def main():
    cmd = sys.argv[1]
    a = api()
    if cmd == "push":
        d = sys.argv[2]
        max_min = float(sys.argv[3].split("=")[1]) if len(sys.argv) > 3 else 180.0
        t0 = time.time()
        while True:
            try:
                r = a.kernels_push(d)
                err = getattr(r, "error", None)
            except Exception as e:  # noqa: BLE001
                r, err = None, repr(e)
            if err and "Maximum batch GPU session count" in str(err) and time.time() - t0 < max_min * 60:
                print("busy, retry in 5 min:", str(err)[:120], flush=True)
                time.sleep(300)
                continue
            note(cmd="push", dir=d, ref=getattr(r, "ref", None), version=getattr(r, "version_number", None), error=err,
                 invalid=getattr(r, "invalid_dataset_sources", None))
            return 0 if not err else 1
    if cmd == "status":
        s = a.kernels_status(sys.argv[2])
        note(cmd="status", ref=sys.argv[2], status=str(getattr(s, "status", s)), failure=getattr(s, "failure_message", None))
        return 0
    if cmd == "logs":
        out = Path(sys.argv[3])
        if out.exists() and any(out.iterdir()):
            sys.exit(f"{out} is not empty")
        out.mkdir(parents=True, exist_ok=True)
        a.kernels_output(sys.argv[2], str(out), file_pattern=r"(\.log|^submission\.csv)$", force=True)
        note(cmd="logs", ref=sys.argv[2], dir=str(out), files=sorted(os.listdir(out)))
        return 0
    if cmd == "log1":
        # one request only (page_size 1): the main log comes with the first page; walking every page hits 429
        from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest  # noqa: PLC0415
        out = Path(sys.argv[3])
        if out.exists() and any(out.iterdir()):
            sys.exit(f"{out} is not empty")
        out.mkdir(parents=True, exist_ok=True)
        owner, slug = sys.argv[2].split("/")
        with a.build_kaggle_client() as k:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug, req.page_size = owner, slug, 1
            resp = k.kernels.kernels_api_client.list_kernel_session_output(req)
        log = resp.log or ""
        (out / f"{slug}.log").write_text(log)
        note(cmd="log1", ref=sys.argv[2], dir=str(out), log_chars=len(log))
        return 0
    if cmd == "version":
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest  # noqa: PLC0415
        r = ApiGetKernelRequest()
        r.user_name, r.kernel_slug = sys.argv[2].split("/")
        with a.build_kaggle_client() as k:
            v = k.kernels.kernels_api_client.get_kernel(r).metadata.current_version_number
        note(cmd="version", ref=sys.argv[2], version=v)
        return 0
    if cmd == "subs":
        for s in a.competition_submissions(COMP, page_size=int(sys.argv[2]) if len(sys.argv) > 2 else 10):
            print(str(getattr(s, "date", ""))[:19], getattr(s, "ref", ""), str(getattr(s, "status", "")), getattr(s, "public_score", None),
                  getattr(s, "error_description", "") or "", (getattr(s, "description", "") or "")[:110], sep=" | ")
        return 0
    if cmd == "slots":
        today, subs = today_subs(a)
        note(cmd="slots", utc_day=str(today), used=len(subs), left=5 - len(subs), subs=subs)
        return 0
    if cmd == "submit":
        ref, ver, msg = sys.argv[2], int(sys.argv[3]), sys.argv[4]
        today, subs = today_subs(a)
        if len(subs) >= 5:
            note(cmd="submit", ref=ref, version=ver, refused=f"no slot left on {today} UTC", used=len(subs))
            return 1
        r = a.competition_submit_code(file_name="submission.csv", message=msg, competition=COMP, kernel=ref, kernel_version=ver)
        note(cmd="submit", ref=ref, version=ver, msg=msg, used_before=len(subs), result=str(r)[:200])
        return 0
    sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
