#!/usr/bin/env python3
"""Open untrusted Kaggle downloads (11-16). Runs INSIDE tools/dbox.sh's box (no network, no keys, the input read-only); pure standard library.
  cbox_unzip.py IN OUT [--budget_gb 150] [--keep_free_gb 50]
Every *.zip below IN is unpacked into OUT (at the zip's relative directory); every other regular file is copied as it is. Kept: regular
files with a clean relative name. Dropped: links, device files, absolute names, names with '..' or a backslash, names longer than 255 per
part. Archives inside an archive stay closed. Nothing comes out executable (mode 0644). Refused before anything is written: more than
max_entries entries, a member that is not stored or deflated, a declared size over the budget, a compression ratio over max_ratio (archives above ratio_floor bytes unpacked); while
writing: a member longer than it declared. Report: OUT/_cbox_unzip.txt. Tests: tests/test_cbox.py."""

import argparse, os, shutil, stat, sys, zipfile
from pathlib import Path


class Refused(Exception):
    pass


REPORT = "_cbox_unzip.txt"


def safe_rel(name):
    if (
        not name
        or "\\" in name
        or name.startswith("/")
        or name.endswith("/")
        or any(ord(c) < 32 or ord(c) == 127 for c in name)
    ):
        return None
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if (
        not parts
        or any(p == ".." or len(p) > 255 for p in parts)
        or parts[0] == REPORT
    ):
        return None
    return "/".join(parts)


def _inside(dest, root):
    r = os.path.realpath(root)
    d = os.path.realpath(dest)
    return d == r or d.startswith(r + os.sep)


def _write(src, dest, limit, left):
    """a NEW file (never through a link, never over an existing one) of at most `limit` bytes; left[0] = the bytes still allowed in all"""
    fd = os.open(
        dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644
    )
    n = 0
    try:
        with os.fdopen(fd, "wb") as f:
            while True:
                b = src.read(1 << 20)
                if not b:
                    break
                n += len(b)
                left[0] -= len(b)
                if n > limit:
                    raise Refused(
                        f"{os.path.basename(str(dest))}: longer than declared ({limit} bytes)"
                    )
                if left[0] < 0:
                    raise Refused("the budget is used up")
                f.write(b)
    except BaseException:
        try:
            os.unlink(dest)
        except OSError:
            pass
        raise
    os.chmod(dest, 0o644)
    return n


def _place(out, rel):
    """the destination of a clean relative name, its directories made; None when the path would leave `out` or exists already"""
    dest = Path(out) / rel
    if not _inside(dest.parent, out):
        return None  # before any directory is made
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not _inside(dest.parent, out) or os.path.lexists(dest):
        return None
    return dest


def unzip(
    zip_path,
    out,
    budget,
    max_entries=300_000,
    max_ratio=250,
    ratio_floor=1 << 20,
    _declared=None,
    left=None,
):
    """-> dict(kept, dropped, bytes). On any failure the files this call wrote are removed and the error goes up."""
    out = Path(out)
    kept = []
    dropped = 0
    left = [budget] if left is None else left
    wrote = []
    done = 0
    try:
        with zipfile.ZipFile(zip_path) as z:
            infos = z.infolist()
            if len(infos) > max_entries:
                raise Refused(f"{len(infos)} entries > {max_entries}")
            for i in infos:
                if i.compress_type not in (
                    zipfile.ZIP_STORED,
                    zipfile.ZIP_DEFLATED,
                ):  # bzip2 / lzma inflate without a length cap (review)
                    raise Refused(
                        f"{i.filename[:80]!r}: compression method {i.compress_type}"
                    )
                if i.is_dir():
                    continue
                mode = i.external_attr >> 16
                rel = safe_rel(i.filename)
                if rel is None or (stat.S_IFMT(mode) not in (0, stat.S_IFREG)):
                    dropped += 1
                    continue
                kept.append(
                    (i, rel, (_declared or {}).get(i.filename, i.file_size))
                )
            tot = sum(k[2] for k in kept)
            if tot > min(budget, left[0]):
                raise Refused(
                    f"{tot} bytes declared > the budget {min(budget, left[0])}"
                )
            packed = max(os.path.getsize(zip_path), 1)
            if tot > ratio_floor and tot / packed > max_ratio:
                raise Refused(
                    f"compression ratio {tot / packed:.0f} > {max_ratio}"
                )
            for i, rel, size in kept:
                dest = _place(out, rel)
                if dest is None:
                    dropped += 1
                    continue
                with z.open(i) as src:
                    wrote.append(dest)
                    done += _write(src, dest, size, left)
    except BaseException:
        for d in wrote:
            try:
                os.unlink(d)
            except OSError:
                pass
        raise
    return dict(kept=len(wrote), dropped=dropped, bytes=done)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--budget_gb", type=float, default=150)
    ap.add_argument("--keep_free_gb", type=float, default=50)
    a = ap.parse_args(argv)
    inp = Path(a.inp)
    out = Path(a.out)
    left = [int(a.budget_gb * (1 << 30))]
    log = []
    rc = 0
    try:
        for root, dirs, files in os.walk(inp, followlinks=False):
            for d in sorted(dirs):
                if os.path.islink(os.path.join(root, d)):
                    log.append(
                        f"{os.path.relpath(os.path.join(root, d), inp)!r}: skipped (a link)"
                    )
            dirs[:] = sorted(
                d for d in dirs if not os.path.islink(os.path.join(root, d))
            )
            for fn in sorted(files):
                p = Path(root) / fn
                rel = safe_rel(str(p.relative_to(inp)))
                if (
                    fn.startswith(".")
                    or p.is_symlink()
                    or not p.is_file()
                    or rel is None
                ):
                    if not fn.startswith("."):
                        log.append(
                            f"{str(p.relative_to(inp))!r}: skipped (a link, a special file or a bad name)"
                        )
                    continue
                try:
                    b = min(
                        left[0],
                        shutil.disk_usage(out).free
                        - int(a.keep_free_gb * (1 << 30)),
                    )
                    if fn.lower().endswith(".zip") and zipfile.is_zipfile(p):
                        sub = _place(out, rel)
                        if sub is None:
                            raise Refused("bad place")
                        r = unzip(p, sub.parent, b, left=left)
                        log.append(
                            f"{rel}: kept {r['kept']} files, {r['bytes']} bytes, dropped {r['dropped']}"
                        )
                    else:
                        size = p.stat().st_size
                        if size > b:
                            raise Refused(f"{size} bytes > the budget {b}")
                        dest = _place(out, rel)
                        if dest is None:
                            raise Refused(
                                "bad place or the name exists already"
                            )
                        with open(p, "rb") as src:
                            n = _write(src, dest, size, left)
                        log.append(f"{rel}: kept 1 file (copied), {n} bytes")
                except (
                    Exception
                ) as e:  # a hostile archive must not stop the others
                    log.append(
                        f"{rel}: REFUSED {type(e).__name__} {str(e)[:200]}"
                    )
                    rc = 3
    finally:
        try:
            with open(out / REPORT, "w") as f:
                f.write("\n".join(log) + "\n")
        except OSError:
            rc = 3
        print("\n".join(log[-30:]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
