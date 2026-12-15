"""12-08 H-PUBEX (PLAN.md): move the published Enveda examples' structures to the end of every list.

The hidden test's molecules are taken to be other molecules than the 250 published examples (train.parquet, ingest_lib
enveda-np-examples). A candidate whose raw InChIKey14 is one of theirs goes to the end of its list (the others keep their order;
at most 25 guesses), so under that assumption no answer moves down. Pure functions; the notebook cell is tools/mknb.py's "pubex".
Tests: tests/test_pubex.py.
"""

TOP = 25


def demote(guesses, bad):
    """Return the guesses with those whose key is in bad moved to the end; guesses = [(smiles, key)]."""
    keep = [g for g in guesses if g[1] not in bad]
    late = [g for g in guesses if g[1] in bad]
    return (keep + late)[:TOP]


def apply(sub, bad, key_of):
    """Return a copy of sub (molecule_id, smiles 'a;b;...') with bad keys moved to the end, and the count of changed lists."""
    out = sub.copy()
    lists, changed = [], 0
    for s in sub.smiles.fillna("").astype(str):
        g = [x.strip() for x in s.split(";") if x.strip()]
        new = [x for x, _ in demote([(x, key_of(x)) for x in g], bad)]
        changed += new != g[:TOP]
        lists.append(";".join(new))
    out["smiles"] = lists
    return out, changed
