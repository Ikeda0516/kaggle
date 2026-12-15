"""SJTU pan anonymous share: list (tree) or download files. usage: sjtu.py list | sjtu.py get OUTDIR PREFIX..."""

import json, sys, os, uuid, time, urllib.request, urllib.parse

B = "https://pan.sjtu.edu.cn"
T = "b1789d4d6ef298565f7f4e8c07603eb9"
_tok = {}


def token():
    if not _tok or time.time() > _tok["t"] + 500:
        u = f"{B}/user/v1/share/verify-extraction-code/{T}?extraction_code=&device_id={uuid.uuid4()}&user_token="
        d = json.load(urllib.request.urlopen(u, timeout=60))
        _tok.update(
            lib=d["libraryId"],
            sp=d["spaceId"],
            acc=d["accessToken"],
            t=time.time(),
        )
    return _tok


def ls(path):
    out, page = [], 1
    while True:
        t = token()
        q = urllib.parse.quote(path)
        d = json.load(
            urllib.request.urlopen(
                f"{B}/api/v1/directory/{t['lib']}/{t['sp']}/{q}?access_token={t['acc']}&page={page}&page_size=200",
                timeout=60,
            )
        )
        out += d["contents"]
        if len(out) >= d["totalNum"] or not d["contents"]:
            return out
        page += 1


def walk(path=""):
    for c in ls(path):
        p = "/".join(c["path"])
        if c["type"] == "dir":
            yield from walk(p)
        else:
            yield p, int(c.get("size", 0))


if __name__ == "__main__":
    if sys.argv[1] == "list":
        tot = 0
        for p, s in walk():
            tot += s
            print(f"{s / 1e9:9.3f} GB  {p}")
        print(f"total {tot / 1e9:.2f} GB")
    else:
        out, pre = sys.argv[2], sys.argv[3:]
        for p, s in walk():
            if not any(p.startswith(x) for x in pre):
                continue
            dst = os.path.join(out, p)
            if os.path.exists(dst) and os.path.getsize(dst) == s:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            t = token()
            url = f"{B}/api/v1/file/{t['lib']}/{t['sp']}/{urllib.parse.quote(p)}?access_token={t['acc']}&download=true"
            with (
                urllib.request.urlopen(url, timeout=600) as r,
                open(dst + ".part", "wb") as f,
            ):
                while b := r.read(1 << 22):
                    f.write(b)
            os.replace(dst + ".part", dst)
            print(f"got {s / 1e9:.3f} GB {p}", flush=True)
