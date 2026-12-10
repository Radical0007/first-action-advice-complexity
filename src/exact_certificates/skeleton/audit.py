"""Read archived plans and independently evaluate directed-cut infeasibility certificates."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3] / "certificates" / "skeleton"


def demand(test, msg):
    if not test:
        raise ValueError(msg)


def verify_cut(caps, power, a, ends, energies, vehicle, direction, cert):
    n, slots = len(a), len(power)
    gate = n + slots
    src, sink = gate+1, gate+2
    source_side = cert["source_side"]
    inside = lambda v: bool(source_side & (1 << v))
    demand(0 <= source_side < 1 << (sink+1) and inside(src) and not inside(sink),
           "invalid source-side cut")
    # Re-evaluate the cut without graphs, residual edges or the flow solver.
    lower = 0
    if direction > 0:
        lower = a[vehicle]+1
    if direction < 0:
        lower = power[0]-a[vehicle]+1
    weights = list(energies) + [-x for x in power] + [-lower]
    weights[n] += lower
    need = sum(x for x in weights if x > 0)
    cut = sum(x for v,x in enumerate(weights) if x > 0 and not inside(v))
    cut += sum(-x for v,x in enumerate(weights) if x < 0 and inside(v))
    for i,c in enumerate(caps):
        if not inside(i):
            continue
        diverted = (direction > 0 and i == vehicle) or (direction < 0 and i != vehicle)
        for t in range(ends[i]+1):
            destination = gate if t == 0 and diverted else n+t
            if not inside(destination):
                cut += c
    if direction and inside(gate) and not inside(n):
        cut += max(sum(energies), lower)-lower
    demand(need == cert["required"] and cut == cert["max_flow"], "wrong cut capacity")
    if direction:
        demand(cut < need and not cert["feasible"], "could move a first coordinate")
    else:
        demand(cut == need and cert["feasible"], "initial flow does not balance")
    return need-cut


def audit(out):
    protocol = json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))
    by_fleet = defaultdict(dict)
    counts, kinds, gaps = Counter(), defaultdict(Counter), Counter()
    profiles_seen = defaultdict(set)
    with (out/"curves.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            row = json.loads(line)
            name, num, a, p = row["fleet"], row["index"], row["action"], row["power"]
            frozen = protocol["fleets"][name]
            caps, residues = frozen["c20"], frozen["r20"]
            n = len(caps)
            ends = [8*(i+1) for i in range(n)]
            energies = [4*(i+1)*c+r for i,(c,r) in enumerate(zip(caps,residues))]
            demand(len(p) == 8*n+1 and sum(a) == p[0] == frozen["p020"], "invalid prefix")
            demand(len(row["plans"]) == n == len(a), "wrong number of vehicles")
            demand(tuple(p) not in profiles_seen[name] and num not in by_fleet[name]
                   and all(prev[0]!=a for prev in by_fleet[name].values()), "duplicate witness")
            profiles_seen[name].add(tuple(p))
            exceptional = [i for i in range(n) if a[i] not in (0,caps[i],residues[i])]
            demand(len(exceptional) <= 1, "several exceptional coordinates")
            if exceptional:
                demand(all(a[i] in (0,caps[i]) for i in range(exceptional[0]+1,n)), "ordering")
            expected_kind = ["edge",exceptional[0]] if exceptional else ["vertex",-1]
            demand(row["geometry"] == expected_kind, "misclassified intersection")
            kinds[name][f"{expected_kind[0]}:{expected_kind[1]}"] += 1
            high, tie = set(row["high"]), row["tied"]
            demand(len(high)==len(row["high"]) and 0 not in high and tie not in high and
                   all(1<=t<=8*n for t in high) and
                   tie == (8*(exceptional[0]+1) if exceptional else None), "priority certificate")
            def rank(t):
                if t in high: return (0,t)
                if t == 0 or t == tie: return (1,0)
                return (2,t)
            totals = [0]*len(p)
            for i, schedule in enumerate(row["plans"]):
                c = caps[i]
                demand(len(schedule)==ends[i]+1 and schedule[0]==a[i]
                       and sum(schedule)==energies[i] and all(0<=x<=c for x in schedule),
                       "bad individual schedule")
                worst_used = max(rank(t) for t,x in enumerate(schedule) if x>0)
                best_free = min(rank(t) for t,x in enumerate(schedule) if x<c)
                demand(worst_used <= best_free, "positive improving exchange")
                for t,x in enumerate(schedule):
                    totals[t] += x
            demand(totals==p, "aggregate mismatch")
            by_fleet[name][num]=(a,p,ends,energies)
            counts[name] += 1
    seen = set()
    with (out/"cuts.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            row=json.loads(line)
            name,num,i,sign=row["fleet"],row["index"],row["vehicle"],row["direction"]
            key=(name,num,i,sign)
            demand(key not in seen, "duplicate flow query")
            seen.add(key)
            a,p,ends,energies=by_fleet[name][num]
            demand((sign==0 and i is None) or (sign in (1,-1) and 0<=i<len(a)), "unexpected query")
            gap=verify_cut(protocol["fleets"][name]["c20"],p,a,ends,energies,i,sign,row)
            gaps[gap] += 1
    expected={name:q["expected"] for name,q in protocol["fleets"].items()}
    demand(dict(counts)==expected and len(seen)==416 and gaps[0]==50, "denominators")
    for name, cases in by_fleet.items():
        for num,(a,*_) in cases.items():
            demand((name,num,None,0) in seen and all((name,num,i,d) in seen
                   for i in range(len(a)) for d in (1,-1)), "incomplete query family")
    files=("curves.jsonl","cuts.jsonl")
    return {"status":"PASS","curves":dict(counts),"types":{f:dict(x) for f,x in kinds.items()},
            "queries":len(seen),"cut_deficits":dict(gaps),"new_flow_calls":0,
            "sha256":{f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in files}}


if __name__=="__main__":
    print(json.dumps(audit(ROOT),indent=2))
