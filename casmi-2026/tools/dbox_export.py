#!/usr/bin/env python3
"""Take ONE file out of a directory an untrusted program wrote (11-16; tools/dbox.sh, tools/dbox.sh: work directories of public pipelines).
  dbox_export.py ROOT REL DEST [--max_mb 200]
The path is walked component by component from ROOT with O_NOFOLLOW (a link anywhere, also ROOT itself, is a refusal); the file must be a
regular file with one hard link and at most max_mb; it is opened O_NONBLOCK (a FIFO cannot hang the reader) and copied to DEST (mode 0644,
written beside DEST under a new
unique name and renamed; DEST's directory must not be writable by the untrusted side). Exit 3 on a refusal, and an older DEST is removed. Standard library only, Python >= 3.8. Tests: tests/test_dbox.py."""

import argparse, os, stat, sys


class Refused(Exception):
    pass


def export(root, rel, dest, max_bytes):
    """a refusal also removes an older DEST (a stale file must not pass for this run's)"""
    try:
        return _export(root, rel, dest, max_bytes)
    except Refused:
        if os.path.lexists(dest) and not os.path.isdir(dest):
            os.unlink(dest)
        raise


def _export(root, rel, dest, max_bytes):
    parts = rel.split("/") if rel else []
    if (
        not parts
        or rel.startswith("/")
        or any(p in ("", ".", "..") or "\x00" in p for p in parts)
    ):
        raise Refused(f"bad relative path {rel!r}")
    fds = []
    try:
        try:
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as e:
            raise Refused(f"root: {e.strerror}")
        fds.append(fd)
        for p in parts[:-1]:
            try:
                fd = os.open(
                    p,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=fds[-1],
                )
            except OSError as e:
                raise Refused(f"{p}: {e.strerror}")
            fds.append(fd)
        try:
            st = os.stat(parts[-1], dir_fd=fds[-1], follow_symlinks=False)
        except OSError as e:
            raise Refused(f"{parts[-1]}: {e.strerror}")
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_nlink != 1
            or st.st_size > max_bytes
        ):
            raise Refused(
                f"{rel}: not a plain file of one link within {max_bytes} bytes"
            )
        try:
            f = os.open(
                parts[-1],
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=fds[-1],
            )
        except OSError as e:
            raise Refused(f"{parts[-1]}: {e.strerror}")
        fds.append(f)
        st2 = os.fstat(f)
        if (
            not stat.S_ISREG(st2.st_mode)
            or st2.st_nlink != 1
            or (st2.st_ino, st2.st_dev) != (st.st_ino, st.st_dev)
        ):
            raise Refused(f"{rel}: changed while it was read")
        tmp = f"{dest}.{os.getpid()}.{os.urandom(4).hex()}.part"
        n = 0
        try:
            with os.fdopen(
                os.open(
                    tmp,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                ),
                "wb",
            ) as o:
                while True:
                    b = os.read(f, 1 << 20)
                    if not b:
                        break
                    n += len(b)
                    if n > max_bytes:
                        raise Refused(f"{rel}: grew past {max_bytes} bytes")
                    o.write(b)
            os.chmod(tmp, 0o644)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return n
    finally:
        for fd in fds:
            os.close(fd)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("rel")
    ap.add_argument("dest")
    ap.add_argument("--max_mb", type=float, default=200)
    a = ap.parse_args(argv)
    try:
        n = export(a.root, a.rel, a.dest, int(a.max_mb * (1 << 20)))
    except Refused as e:
        print("REFUSED", e, file=sys.stderr)
        return 3
    print(f"{a.rel}: {n} bytes -> {a.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
