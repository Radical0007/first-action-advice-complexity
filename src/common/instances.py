"""Frozen E3/E4 inputs and the specified local E5 extension."""
from .exact import Fleet
from .io import CERTIFICATES, records, require


E3 = Fleet((20, 20, 30), (90, 170, 375), (8, 16, 24), 36)
E4 = Fleet((20, 20, 40, 50), (90, 170, 500, 825), (8, 16, 24, 32), 66)
E5 = Fleet((20, 20, 30, 80, 78), (90, 170, 375, 1320, 1599), (8, 16, 24, 32, 40), 114)
RESIDUES_E5 = (10, 10, 15, 40, 39)
FLEETS = {"E3": E3, "E4": E4, "E5": E5}
FROZEN = CERTIFICATES / "skeleton"


def input_curves(label):
    source = (CERTIFICATES / "exp1_e5/curves_e5.jsonl" if label == "E5"
              else FROZEN / "curves.jsonl")
    curves = [curve for curve in records(source) if curve["fleet"] == label]
    expected = {"E3": 11, "E4": 33, "E5": 103}[label]
    require([curve["index"] for curve in curves] == list(range(expected)), ("input curves", label))
    require(len({tuple(curve["power"]) for curve in curves}) == expected, ("distinct curves", label))
    return curves
