"""Conditional matching, for explicit slots with a known one-to-one correspondence."""

import random, sys
from pathlib import Path
from time import perf_counter
from difflib import SequenceMatcher
from origami import SemanticEquivalence
from study import save

OLD = """regular|urgent|ordinary|pressing
paper|digital|printed|electronic
monthly|weekly|every month|every week
indoor|outdoor|inside|outside
private|public|confidential|open
summer|winter|warm season|cold season"""
FRESH = """guilty|innocent|culpable|blameless
heavy|light|weighty|featherweight
permanent|temporary|lasting|short term
complex|simple|intricate|straightforward
wealthy|poor|affluent|impoverished
noisy|quiet|loud|silent
difficult|easy|challenging|effortless
fast|slow|rapid|sluggish
artificial|natural|synthetic|organic
shallow|deep|superficial|profound
expensive|cheap|costly|inexpensive
first|last|initial|final
contract|expand|shrink|grow
donor|recipient|giver|receiver
supervisor|subordinate|boss|employee
tenant|landlord|renter|property owner
absence|presence|missing|present
arrive|depart|come|leave
pass|fail|succeed|flunk
teacher|pupil|instructor|student
profit|loss|gain|deficit
empty|full|vacant|filled
before|after|earlier|later
export|import|sell abroad|buy from abroad"""


def vote(x):
    return "same" if x > 0 else "reversed" if x < 0 else "review"


def run(model, root, name):
    result = {}
    with SemanticEquivalence(model, backend="mlx") as r:
        for group, items in [("old", OLD), ("fresh", FRESH)]:
            rows = items.splitlines()
            order = [i % 2 for i in range(len(rows))]
            random.Random(65455).shuffle(order)
            records = []
            start = perf_counter()
            for row, swap in zip(rows, order):
                a, b, x, y = row.split("|")
                if swap:
                    x, y = y, x
                info = r.align_values((a, b), (x, y), trace=True)
                (u, v), (p, q) = info["similarities"]

                def text(s, t):
                    return SequenceMatcher(None, s, t).ratio()

                info.update(
                    expected=("same", "reversed")[swap],
                    one_side=vote(u - v),
                    independent=vote((u > v) + (q > p) - 1),
                    assignment=vote(u + q - p - v),
                    surface=vote(text(a, x) + text(b, y) - text(a, y) - text(b, x)),
                )
                if info["label"] != info["assignment"]:
                    raise ValueError("Assignment disagreement")
                records.append(info)
            result[group] = dict(records=records, seconds=perf_counter() - start)
    save(root / (name + "-values.json"), result)


if __name__ == "__main__":
    for m, k in zip(sys.argv[2:], ("qwen", "smol"), strict=True):
        run(m, Path(sys.argv[1]), k)
