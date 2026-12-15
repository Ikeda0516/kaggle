#!/usr/bin/env python3
"""One-step natural-product transformations of known structures (11-16, H-GEN1 in PLAN.md): candidates for molecules that are in no
database (novelty class 3), made from database structures whose mass differs from the query's by a common biosynthetic step.
  RULES[name] = (mass difference product - parent, reaction SMARTS)
  apply_rule(smiles, name, max_products=64) -> the products as canonical SMILES without stereo (unique, sanitised; [] for a bad input)
  parent_masses(M) -> [(rule, M - difference)]: where to look for the parents of a query of neutral mass M
Tests: tests/test_derive.py (every rule's products have the mass difference it claims)."""

from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
CH2, O, H2, H2O, C2H2O = (
    14.0156500642,
    15.9949146221,
    2.0156500642,
    18.0105646863,
    42.0105646863,
)
HEX, DHEX, PEN, GLCA = (
    162.0528234315,
    146.0579088094,
    132.0422587452,
    176.0320879894,
)
_SUG = {
    "hex": "[CX4]1[OX2][CX4]([CH2][OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]",
    "dhex": "[CX4]1[OX2][CX4]([CH3])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]",
    "pen": "[CX4]1[OX2][CH2][CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]",
    "glca": "[CX4]1[OX2][CX4]([CX3](=[OX1])[OX2H1])[CX4]([OX2H1])[CX4]([OX2H1])[CX4]1[OX2H1]",
}
RULES = {
    "O-methyl": (CH2, "[OX2H1:1]>>[O:1]C"),
    "O-demethyl": (-CH2, "[OX2:1][CH3]>>[O:1]"),
    "N-methyl": (CH2, "[NX3;H1,H2;!$(N-C=[O,S,N]):1]>>[N:1]C"),
    "N-demethyl": (-CH2, "[NX3:1][CH3]>>[N:1]"),
    "C-methyl": (CH2, "[#6;H1,H2,H3;!$([CX3]=O):1]>>[*:1]C"),
    "C-demethyl": (-CH2, "[#6:1][CH3]>>[*:1]"),
    "hydroxyl": (O, "[#6;H1,H2,H3;!$([CX3]=O):1]>>[*:1]O"),
    "dehydroxyl": (-O, "[#6:1][OX2H1]>>[*:1]"),
    "reduce-CC": (H2, "[CX3:1]=[CX3:2]>>[C:1][C:2]"),
    "desaturate": (-H2, "[CX4;!H0:1][CX4;!H0:2]>>[C:1]=[C:2]"),
    "reduce-CO": (
        H2,
        "[CX3;$(C([#6])[#6]),$([CH1][#6]):1]=[OX1:2]>>[C:1][O:2]",
    ),
    "oxidize-OH": (-H2, "[CX4;!H0:1][OX2H1:2]>>[C:1]=[O:2]"),
    "dehydrate": (-H2O, "[CX4;!H0:1][CX4:2][OX2H1]>>[C:1]=[C:2]"),
    "hydrate": (H2O, "[CX3:1]=[CX3:2]>>[C:1][C:2]O"),
    "acetyl": (C2H2O, "[OX2H1,NX3H2,NX3H1;!$(*-C=O):1]>>[*:1]C(C)=O"),
    "deacetyl": (-C2H2O, "[O,N;!$([OX2H1]):1][CX3](=[OX1])[CH3]>>[*:1]"),
    "hexosyl": (HEX, "[OX2H1;!$(O-C=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1O"),
    "dehexosyl": (-HEX, f"[OX2:1]{_SUG['hex']}>>[O:1]"),
    "deoxyhexosyl": (DHEX, "[OX2H1;!$(O-C=O):1]>>[O:1]C1OC(C)C(O)C(O)C1O"),
    "dedeoxyhexosyl": (-DHEX, f"[OX2:1]{_SUG['dhex']}>>[O:1]"),
    "pentosyl": (PEN, "[OX2H1;!$(O-C=O):1]>>[O:1]C1OCC(O)C(O)C1O"),
    "depentosyl": (-PEN, f"[OX2:1]{_SUG['pen']}>>[O:1]"),
    "glucuronyl": (GLCA, "[OX2H1;!$(O-C=O):1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O"),
    "deglucuronyl": (-GLCA, f"[OX2:1]{_SUG['glca']}>>[O:1]"),
}


@lru_cache(maxsize=None)
def _rxn(name):
    return AllChem.ReactionFromSmarts(RULES[name][1])


def apply_rule(smiles, name, max_products=64):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return []
    Chem.RemoveStereochemistry(m)
    out = []
    seen = set()
    try:
        sets = _rxn(name).RunReactants((m,), maxProducts=max_products * 4)
    except Exception:
        return []
    for ps in sets:
        p = ps[0]
        try:
            Chem.SanitizeMol(p)
            Chem.RemoveStereochemistry(p)
            s = Chem.MolToSmiles(p)
        except Exception:
            continue
        if s not in seen and "." not in s:
            seen.add(s)
            out.append(s)
            if len(out) >= max_products:
                break
    return out


def parent_masses(M):
    return [(n, M - d) for n, (d, _) in RULES.items()]
