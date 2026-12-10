"""Generate exact feasible schedules and Hoffman cuts for the revised Example 1."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.exact import Fleet, schedule
from common.io import Timer, require, write_json, ROOT


OUT = ROOT / "example1"
C = (Q(1), Q(1))
D = (Q(3, 2), Q(3))
T = (2, 5)
P0 = Q(1)
EXAMPLES = [
    ("A", (Q(1), Q(0), Q(1, 2), Q(1), Q(1), Q(1)), (Q(1), Q(0))),
    ("B", (Q(1), Q(2), Q(3, 2), Q(0), Q(0), Q(0)), (Q(0), Q(1))),
    ("C", (Q(1), Q(2), Q(0), Q(1), Q(1, 2), Q(0)), (Q(1, 2), Q(1, 2))),
]


def scaled(x):
    result = 2*x
    require(result.denominator == 1, "nonintegral scale")
    return result.numerator


def main():
    timer = Timer()
    fleet = Fleet(tuple(map(scaled, C)), tuple(map(scaled, D)), T, scaled(P0))
    outputs = []
    count = 0
    for label, curve, first in EXAMPLES:
        target, want = list(map(scaled, curve)), list(map(scaled, first))
        future = [(a,a) for a in target[1:]]
        plan, cut = schedule(fleet, future)
        require(cut is None and [a[0] for a in plan] == want, ("expected singleton plan", label))
        cuts = []
        for i, sign in product(range(2), (-1, 1)):
            group = {i} if sign > 0 else {1-i}
            bound = want[i]+1 if sign>0 else fleet.p0-want[i]+1
            answer, proof = schedule(fleet, future, threshold=(group, bound))
            require(answer is None and proof["deficit"] > 0, ("threshold not separated", label,i,sign))
            cuts.append({"car":i,"sign":sign,"cut":proof})
            count += 1
        outputs.append({"example":label,"p_scaled":target,"first_scaled":want,"plans_scaled":plan,"cuts":cuts})
    write_json(OUT / "example1_certificate.json", {
        "status":"COMPLETED","failures":0,"scale":2,"c_scaled":list(fleet.caps),"d_scaled":list(fleet.demands),
        "ends":list(T),"p0_scaled":fleet.p0,"instances":outputs,"feasible_controls":3,"strict_integer_cuts":count,
        "flow_calls":3+count,"zero_tolerance_menu":3,"resources":timer.read(),
    })
    print("Example 1: 3 complete plans, 12 strict cuts.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
