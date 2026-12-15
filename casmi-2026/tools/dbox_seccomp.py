#!/usr/bin/env python3
"""The seccomp filter of tools/dbox.sh's box (11-16 review: bubblewrap alone leaves nested user namespaces and the kernel's
privileged-only paths reachable on a 5.4 kernel). A classic-BPF program for x86_64, written as bytes for `bwrap --seccomp FD`:
  another architecture -> the process is killed; the x32 numbers and DENY's system calls -> EPERM; clone with any namespace flag -> EPERM;
  clone3 -> ENOSYS (the C library then uses clone); everything else is allowed.
  dbox_seccomp.py OUT     Standard library only, Python >= 3.8. Tests: tests/test_dbox.py (a small BPF interpreter)."""

import os, struct, sys

ARCH_X86_64 = 0xC000003E
ALLOW = 0x7FFF0000
KILL = 0x80000000
ERRNO = 0x00050000
EPERM = 1
ENOSYS = 38
NSFLAGS = (
    0x00020000
    | 0x02000000
    | 0x04000000
    | 0x08000000
    | 0x10000000
    | 0x20000000
    | 0x40000000
)  # CLONE_NEWNS/CGROUP/UTS/IPC/USER/PID/NET
DENY = {
    "ptrace": 101,
    "pivot_root": 155,
    "chroot": 161,
    "mount": 165,
    "umount2": 166,
    "swapon": 167,
    "swapoff": 168,
    "reboot": 169,
    "init_module": 175,
    "delete_module": 176,
    "kexec_load": 246,
    "add_key": 248,
    "request_key": 249,
    "keyctl": 250,
    "unshare": 272,
    "perf_event_open": 298,
    "open_by_handle_at": 304,
    "setns": 308,
    "process_vm_readv": 310,
    "process_vm_writev": 311,
    "finit_module": 313,
    "kexec_file_load": 320,
    "bpf": 321,
    "userfaultfd": 323,
    "io_uring_setup": 425,
    "io_uring_enter": 426,
    "io_uring_register": 427,
    "open_tree": 428,
    "move_mount": 429,
    "fsopen": 430,
    "fsconfig": 431,
    "fsmount": 432,
    "fspick": 433,
}
CLONE, CLONE3 = 56, 435
LD, JEQ, JGE, JSET, RET = 0x20, 0x15, 0x35, 0x45, 0x06


def program():
    """[(code, jt, jf, k)] with jt / jf as labels, resolved to relative offsets"""
    p = [
        (LD, None, None, 4),
        (JEQ, None, "kill", ARCH_X86_64),
        (LD, None, None, 0),
        (JGE, "eperm", None, 0x40000000),
    ]
    p += [(JEQ, "eperm", None, n) for n in sorted(DENY.values())]
    p += [
        (JEQ, "enosys", None, CLONE3),
        (JEQ, None, "allow", CLONE),
        (LD, None, None, 16),
        (JSET, "eperm", "allow", NSFLAGS),
    ]
    labels = {}
    for name, k in (
        ("allow", ALLOW),
        ("eperm", ERRNO | EPERM),
        ("enosys", ERRNO | ENOSYS),
        ("kill", KILL),
    ):
        labels[name] = len(p)
        p.append((RET, None, None, k))
    out = []
    for i, (code, jt, jf, k) in enumerate(p):
        a = labels[jt] - i - 1 if jt else 0
        b = labels[jf] - i - 1 if jf else 0
        assert 0 <= a < 256 and 0 <= b < 256
        out.append((code, a, b, k))
    return out


def blob():
    return b"".join(struct.pack("<HBBI", *ins) for ins in program())


if __name__ == "__main__":
    tmp = sys.argv[1] + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(blob())
    os.replace(tmp, sys.argv[1])
