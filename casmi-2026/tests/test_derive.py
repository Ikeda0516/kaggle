"""tools/derive.py (11-16, H-GEN1 in PLAN.md): one-step natural-product transformations of known structures."""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import derive as G
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt

can = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
mass = lambda s: ExactMolWt(Chem.MolFromSmiles(s))


def test_rules_have_the_mass_difference_they_claim():
    probes = {
        "O-methyl": "Oc1ccccc1",
        "O-demethyl": "COc1ccccc1",
        "N-methyl": "NCCc1ccccc1",
        "N-demethyl": "CNCCc1ccccc1",
        "C-methyl": "Oc1ccccc1",
        "C-demethyl": "Cc1ccccc1O",
        "hydroxyl": "CCc1ccccc1",
        "dehydroxyl": "OCCc1ccccc1",
        "reduce-CC": "C=CCO",
        "desaturate": "CCCO",
        "reduce-CO": "CC(=O)CC",
        "oxidize-OH": "CC(O)CC",
        "dehydrate": "CC(O)CC",
        "hydrate": "CC=CC",
        "acetyl": "OCCc1ccccc1",
        "deacetyl": "CC(=O)OCCc1ccccc1",
        "hexosyl": "Oc1ccccc1",
        "dehexosyl": "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "deoxyhexosyl": "Oc1ccccc1",
        "dedeoxyhexosyl": "CC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "pentosyl": "Oc1ccccc1",
        "depentosyl": "OC1COC(Oc2ccccc2)C(O)C1O",
        "glucuronyl": "Oc1ccccc1",
        "deglucuronyl": "O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O",
    }
    assert set(probes) == set(G.RULES)
    for name, smi in probes.items():
        prods = G.apply_rule(smi, name)
        assert prods, name
        for p in prods:
            assert mass(p) - mass(smi) == pytest.approx(
                G.RULES[name][0], abs=1e-4
            ), (name, p)


def test_known_products():
    assert can("COc1ccccc1") in G.apply_rule("Oc1ccccc1", "O-methyl") and can(
        "Oc1ccccc1"
    ) in G.apply_rule("COc1ccccc1", "O-demethyl")
    assert can("Oc1ccccc1") in G.apply_rule(
        "OCC1OC(Oc2ccccc2)C(O)C(O)C1O", "dehexosyl"
    )
    assert can("OCC1OC(Oc2ccccc2)C(O)C(O)C1O") in G.apply_rule(
        "Oc1ccccc1", "hexosyl"
    )
    assert (
        G.apply_rule("c1ccccc1", "O-methyl") == []
        and G.apply_rule("not a smiles", "O-methyl") == []
    )
    assert (
        len(G.apply_rule("CCCCCCCCCCCCCCCCCCCC", "hydroxyl", max_products=5))
        <= 5
    )
    # stereo is dropped (the metric ignores it), products are unique
    p = G.apply_rule("C[C@H](O)c1ccccc1", "O-methyl")
    assert p == [can("CC(OC)c1ccccc1")]


def test_plan_gives_the_parent_mass_of_every_rule():
    pl = dict(G.parent_masses(300.0))
    assert (
        pl["O-methyl"] == pytest.approx(300.0 - 14.01565, abs=1e-4)
        and pl["dehexosyl"] == pytest.approx(300.0 + 162.05282, abs=1e-4)
        and len(pl) == len(G.RULES)
    )
