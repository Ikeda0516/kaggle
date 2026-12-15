import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import subform as S


def test_parse_fmt_mass():
    c = S.parse("C6H12O6")
    assert c == {"C": 6, "H": 12, "O": 6} and S.fmt(c) == "C6H12O6"
    assert (
        abs(S.mass(S.parse("H2O")) - 18.010565) < 1e-5
        and S.fmt({"C": 1, "H": 0, "Cl": 1}) == "CCl"
    )


def test_annotate_finds_neutral_fragments_with_the_adduct():
    # caffeine C8H10N4O2 [M+H]+ 195.0877; fragment C6H7N3O (+H) at 138.0662; a noise peak at 100.5 gets nothing
    a = S.annotate(
        "C8H10N4O2", "[M+H]+", [138.0662, 195.0877, 100.5], [50.0, 100.0, 10.0]
    )
    assert a["formula"] == ["C6H7N3O", "C8H10N4O2"] and a["inten"] == [
        50.0,
        100.0,
    ]
    assert abs(a["formula_mass_no_adduct"][1] - 194.08038) < 1e-4
    na = S.annotate("C8H10N4O2", "[M+Na]+", [217.0696], [1.0])
    assert na["formula"] == ["C8H10N4O2"]


def test_annotate_respects_element_bounds_and_unsupported_input():
    a = S.annotate(
        "C2H6O", "[M+H]+", [47.0491, 61.0284], [1.0, 1.0]
    )  # 61.0284 = C2H5O2 needs a second O: not a sub-formula
    assert a["formula"] == ["C2H6O"]
    assert (
        S.annotate("C2H6O", "[M-H]-", [45.0], [1.0]) is None
        and S.annotate("C2H6Xx", "[M+H]+", [47.0], [1.0]) is None
    )
