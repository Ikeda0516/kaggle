"""12-11 H-NO7U (PLAN.md): exp/2026-12-04/box_nb.py on a set whose libraries are NOT swapped for filtered copies.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib, CUDA_VISIBLE_DEVICES): python exp/2026-12-11/box_u.py NB_DIR HOURS TAG SET ANS
e.g. SET np3u, ANS ans_np3: the np3 questions ($B/in/np3u_comp = a copy of np3_comp) with MassBank, GNPS-full and extlib as
published, so the answers' own spectra are in those libraries (class 1 found through libraries that train does not hold).
The runner reports leak "yes" for the libraries: that is the design, as in exp/2026-12-08/box_ev.py. Out: allnb/own/TAG@SET/.
Tests: tests/test_box_u.py."""

import sys

HOURS = 10


def register(s, ans, sets, hours):
    """Add the unfiltered set s (answers ans) to this process's tables only; a filtered set's name is refused."""
    if not s.endswith("u") or (s in sets and sets[s][1]):
        raise SystemExit(f"{s}: an unfiltered set's name must end with 'u' and must not be a filtered set")
    sets.setdefault(s, (ans, {}))
    hours.setdefault(s, HOURS)


def main():
    sys.path[:0] = ["tools", "exp/2026-12-04"]
    from casmi import allnb  # noqa: PLC0415

    nb_dir, hours, tag, s, ans = sys.argv[1:6]
    register(s, ans, allnb.SETS, allnb.HOURS)
    import box_nb  # noqa: PLC0415

    sys.argv = ["box_nb.py", nb_dir, s, hours, tag]
    return box_nb.main()


if __name__ == "__main__":
    sys.exit(main())
