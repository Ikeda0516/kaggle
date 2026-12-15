"""Names shared by the pack and everything that reads it."""

# Lists of the chains, and our own: the late candidates dropped.
CHAINS = ("ma5_base", "ma509_base", "ma509_kmax1", "ma509_kmax0")
OWN = {"own_p5": "ma5_base", "own_k1p5": "ma509_kmax1"}
LISTS = CHAINS + tuple(OWN)
NUM = (
    "library_max",
    "ice",
    "gl",
    "neural_cos",
    "neural_fp",
    "neural_score",
    "neural_std",
)
RANKS = (
    "baseline_rank",
    "main_rank",
    "prefusion_rank",
    "engine2_rank",
    "pubchem_rank",
)
# The sets that may be used to choose anything (their tune half only).
OLD = (
    "b1n",
    "b1n2f",
    "cv2alf3",
    "cv2blf3",
    "nk2f",
    "nkf",
    "np2b2f",
    "np3",
)
# Shares of Trust CV v4. The lab's number differs a little from
# exp/2026-11-28/tcv4.py: molecules are unique per (structure, group).
PARTS = (
    (0.10, ("A1",)),
    (0.10, ("B1",)),
    (0.3375, ("N2", "A2")),
    (0.1125, ("K2",)),
    (0.35, ("N3", "C3", "K3")),
)
# The sets where the chain's scorers never saw the answers' spectra. In
# the b1n-type sets they did, so every number that uses the chain's
# scores looks better there than it is: the target of the searches is
# the Trust CV of the clean sets (PLAN.md H-RANKLAB, 11-29 18:10).
CLEAN = ("cv2alf3", "cv2blf3", "nk2f", "nkf", "np2b2f", "np3")
