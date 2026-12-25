"""Exploratory, label-free rerun. Test executions and sensor laws separately."""

from collections import Counter
from pathlib import Path
from itertools import product
import argparse, sys
from origami.evolve import discover_observations

from systems import observe, read, write, ABC, CHANNELS, KINDS


def signatures(s):
    # Independently enumerate all possible synchronized, clean snapshots.
    p = s["ports"]
    k = s["kind"]
    for t in product((0, 1), repeat=8):
        a, b, c, d = t[:4]
        if k == "redundant" and a ^ b != c ^ d:
            continue
        if k == "single":
            bit = a
        elif k == "boolean":
            bit = s["table"][a + 2 * b + 4 * c]
        elif k == "triple":
            bit = a ^ b ^ c
        else:
            bit = a ^ b
        yield (bit, c ^ d if k == "dual" else 0), dict(zip(p, t))


def exact(s, r):
    if not r["accepted"]:
        return False, False
    # Require a one-to-one correspondence up to renaming observation values.
    # Compute tuple indices here separately from the library's decoder.
    mapping = {}
    for label, row in signatures(s):
        code = 0
        for bit, rule in enumerate(r["rules"]):
            key = 0
            for j in reversed(rule["indices"]):
                key = 2 * key + row[CHANNELS[j]]
            code += rule["table"][key] * 2**bit
        if mapping.setdefault(label, code) != code:
            return False, False
    if len(set(mapping.values())) != len(mapping):
        return False, False
    p = r["model"]
    pairs = [(0, 0)]
    seen = set()
    for z, x in pairs:
        if (z, x) in seen:
            continue
        seen.add((z, x))
        key = s["signals"][z], int(s["kind"] == "dual" and z // 2 == 0)
        if p["output"][x] != mapping[key]:
            return True, False
        for i in range(3):
            pairs.append((s["maps"][i][z], p["next"][x][i]))
    return True, True


def run(src, dest):
    rows = []
    for i, s in enumerate(read(src / "fixtures.json")):
        if s["kind"] not in KINDS:
            continue
        for n in (0, 1):
            counts = Counter()

            def cb(steps, ports):
                w = tuple(ABC.index(a) for a in steps)
                snapshot = observe(s, w, counts[w], n * 0.04)
                counts[w] += 1
                return {key: snapshot[key] for key in ports}

            # No task oracle, new instance, same simulated sensor stream.
            model = discover_observations(
                list(ABC),
                dict(zip(CHANNELS, s["fees"])),
                cb,
                budget=8200,
                seed=41,
                cost=lambda w: 1 + len(w) // 10,
            )
            r = model.report
            if r["target_calls"] or any(x["ports"] is None for x in r["observations"]):
                raise ValueError("Unexpected task access")
            rules, program = exact(s, r)
            rows.append(
                dict(
                    case=i,
                    kind=s["kind"],
                    noise=n,
                    correct_rules=rules,
                    exact=program,
                    record=r,
                )
            )
    write(dest, rows)
    for n in (0, 1):
        group = [x for x in rows if x["noise"] == n]
        print(
            "noise",
            n,
            "accepted",
            sum(x["record"]["accepted"] for x in group),
            "rules",
            sum(x["correct_rules"] for x in group),
            "whole program",
            sum(x["exact"] for x in group),
            "spent",
            sum(x["record"]["spent"] for x in group),
        )
        print(Counter(x["kind"] for x in group if x["exact"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.folder, args.out)
