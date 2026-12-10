"""Independent, read-only check of serialized certificates; no fleet enumeration or flow solve."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "certificates" / "enumeration"


def expect(test, message):
    if not test:
        raise ValueError(message)


def check_archive(out):
    configs = json.loads((out/"configs.json").read_text(encoding="utf-8"))
    expect(len(configs) == 80 and len({(tuple(r[1]),tuple(r[2])) for r in configs}) == 80,
           "missing or duplicate configurations")
    counts = Counter()
    stats = Counter()
    state_keys = set()
    keys = set()
    last = -1
    subtotal = Counter()
    def close_config():
        if last != -1:
            r = configs[last]
            expect([subtotal["schedules"], len(state_keys), len(keys)] == r[3:],
                   "configuration denominator disagrees with rows")
            counts["states"] += len(state_keys)
    with gzip.open(out/"fibers.jsonl.gz", "rt", encoding="utf-8") as fp:
        for record in fp:
            ident, demand, power, number, mask, witness = json.loads(record)
            expect(0 <= ident < len(configs) and configs[ident][0] == ident, "config lookup")
            if ident != last:
                expect(ident == last+1, "ordering")
                close_config()
                keys.clear()
                state_keys.clear()
                subtotal.clear()
                last = ident
            _, caps, ends, *_ = configs[ident]
            state_keys.add((tuple(demand), power[0]))
            key = (tuple(demand), tuple(power))
            expect(key not in keys and sum(demand) == sum(power), "duplicate fiber or unbalanced totals")
            keys.add(key)
            expect(0 < mask < 1 << 27 and mask.bit_count() <= number and number > 0, "first support")
            expect(0 <= witness < 27 and mask & (1 << witness), "absent witness")
            acceptable = 0
            for j in range(mask.bit_length()):
                if not (mask & (1 << j)):
                    continue
                action = [j // (3**i) % 3 for i in range(3)]
                expect(sum(action) == power[0] and all(
                    0 <= a <= c and 0 <= e-a <= t*c for a,c,e,t in zip(action,caps,demand,ends)),
                    "recorded support has an illegal first action")
                outside = sum(a not in (0, c, e % c) for a,c,e in zip(action,caps,demand))
                if outside <= 1:
                    acceptable += 1
                if j == witness:
                    expect(outside <= 1, "witness fails structural property")
            expect(acceptable > 0, "uncovered archived fiber")
            stats["singleton_integer_first_support"] += mask.bit_count() == 1
            stats["several_integer_first_options"] += mask.bit_count() > 1
            stats["some_integer_actions_outside_menu"] += acceptable < mask.bit_count()
            stats["only_one_integer_menu_witness"] += acceptable == 1
            counts["fibers"] += 1
            counts["schedules"] += number
            subtotal["schedules"] += number
    close_config()
    expect(last == 79 and counts["schedules"] == 77482, "population denominator")
    word_ids, powers = set(), set()
    lower = Counter()
    with gzip.open(out/"lower.jsonl.gz", "rt", encoding="utf-8") as fp:
        for record in fp:
            n, word, highmask, plans, p = json.loads(record)
            expect(len(word) == n == len(plans) and sum(word) == n, "bad construction word")
            expect(all(x in (0,1,2) for x in word) and len(p) == 4*n+1 and p[0] == n,
                   "bad doubled prefix")
            full_horizon = range(4*n+1)
            above = {t for t in full_horizon if highmask & (1 << t)}
            expect(0 not in above and highmask < 1 << (4*n+1), "bad priority index")
            def priority(t):
                return (0 if t in above else 1 if t == 0 else 2, t)
            totals = [0] * len(p)
            for i, (fullmask, half) in enumerate(plans, 1):
                end = 4*i
                expect(0 <= half <= end and 0 <= fullmask < 1 << (end+1)
                       and not fullmask & (1 << half), "unavailable or duplicated slot")
                expect(fullmask.bit_count()*2 + 1 == 4*i-1, "wrong individual energy")
                before_zero = sum(t <= end for t in above)
                expect(before_zero == 2*i - word[i-1], "bad common order before slot zero")
                for t in range(end+1):
                    full = bool(fullmask & (1 << t))
                    expect(full == (priority(t) < priority(half)), "non-optimal exchange certificate")
                    delivered = 2 if full else int(t == half)
                    totals[t] += delivered
                    if t == 0:
                        expect(delivered == word[i-1], "wrong forced coordinate")
            expect(totals == p and (n,tuple(word)) not in word_ids and (n,tuple(p)) not in powers,
                   "nonunique certificate or false aggregate")
            word_ids.add((n,tuple(word)))
            powers.add((n,tuple(p)))
            lower[n] += 1
    expect([lower[n] for n in range(2,9)] == [3,7,19,51,141,393,1107], "lower denominator")
    seen = set()
    with (out/"flow.jsonl").open(encoding="utf-8") as fp:
        for record in fp:
            tag, i, sense, actual, declared = json.loads(record)
            if tag[0] == "scout":
                expected = (2,0,1)[tag[1]]
                expect(i == 0, "unregistered scout coordinate")
            else:
                expect(tag[0] == "lower" and 2 <= tag[1] <= 4 and
                       (tag[1],tuple(tag[2])) in word_ids and 0 <= i < tag[1], "unknown flow case")
                expected = tag[2][i]
            ident = (json.dumps(tag),i,sense)
            expect(sense in (-1,1) and actual == declared == expected and ident not in seen,
                   "missing or incorrect flow bound")
            seen.add(ident)
    expect(len(seen) == 212, "flow count")
    cert_files = ("configs.json","fibers.jsonl.gz","lower.jsonl.gz","flow.jsonl")
    hashes = {f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in cert_files}
    return {"status":"PASS","population":dict(counts),"population_diagnostics":dict(stats),
            "lower_cases":sum(lower.values()),"coordinate_flow_bounds":len(seen),
            "new_flow_solves":0,"new_schedules_generated":0,"sha256":hashes}


if __name__ == "__main__":
    print(json.dumps(check_archive(ROOT), indent=2))
