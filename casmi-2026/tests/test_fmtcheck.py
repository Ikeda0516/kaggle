import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp" / "2026-12-14"))
import fmtcheck  # noqa: E402


def w(p, rows):
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(p, index=False)
    return p


def test_check(tmp_path):
    key = lambda s: "" if s == "bad" else s.upper()  # noqa: E731
    sm = w(tmp_path / "s.csv", [("a", "C"), ("b", "C")])
    full = ";".join("c" + "n" * i for i in range(25))
    assert fmtcheck.check(w(tmp_path / "1.csv", [("b", full), ("a", "c;n")]), sm, key)["pass"]
    for rows, field in [([("a", full)], "ids_ok"), ([("a", full), ("b", "")], "empty_rows"), ([("a", full), ("b", "c;;n")], "empty_items"),
                        ([("a", full), ("b", "c;C")], "repeat_key"), ([("a", full), ("b", "nan")], "nan_text"),
                        ([("a", full), ("b", "c;bad")], "unreadable"), ([("a", full), ("b", full + ";cc")], "over25")]:
        r = fmtcheck.check(w(tmp_path / "2.csv", rows), sm, key)
        assert not r["pass"] and (r[field] if field != "ids_ok" else not r[field]), field
