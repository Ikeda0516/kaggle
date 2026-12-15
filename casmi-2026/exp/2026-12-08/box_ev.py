"""12-08 H-EV250: exp/2026-12-04/box_nb.py on the class-1 set ev250 (exp/2026-12-08/build_ev250.py), without touching casmi.allnb.

usage (DL-BoxII, cwd ~/casmi, PYTHONPATH src:pylib, CUDA_VISIBLE_DEVICES): python exp/2026-12-08/box_ev.py NB_DIR HOURS TAG
The set's answers are ans_ev250; no library is swapped for a filtered copy (class 1 keeps its library spectra), so the runner
reports leak "yes" for the libraries: that is the design here, not an accident. Out: /var/tmp/casmi_base/allnb/own/TAG@ev250/.
"""

import sys

sys.path[:0] = ["tools", "exp/2026-12-04"]

from casmi import allnb  # noqa: E402

SET = "ev250"


def register():
    """Add the set to this process's copy of casmi.allnb only."""
    allnb.SETS.setdefault(SET, ("ans_ev250", {}))
    allnb.HOURS.setdefault(SET, 6)


def main():
    """Run box_nb.py with the set."""
    nb_dir, hours, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    register()
    import box_nb  # noqa: PLC0415

    sys.argv = ["box_nb.py", nb_dir, SET, hours, tag]
    return box_nb.main()


if __name__ == "__main__":
    sys.exit(main())
