"""Compare correction transfer to matched conventional readouts on identical states."""

import json, sys, time
import numpy as np
from dataclasses import asdict
from origami import Runtime, from_pretrained
from origami.portable.direction import unit
from runtime_checks import roles

fresh = [
    (
        ["door", "window", "gate"],
        "closed",
        ["open", "locked"],
        ["You can walk through the gate.", "A key is required at the gate."],
    ),
    (
        ["server", "printer", "router"],
        "offline",
        ["repaired", "removed"],
        ["The router works again.", "The router was taken away."],
    ),
    (
        ["coat", "shirt", "sweater"],
        "dirty",
        ["washed", "discarded"],
        ["The sweater went through the laundry.", "The sweater ended up in the trash."],
    ),
    (
        ["bridge", "tunnel", "road"],
        "under review",
        ["safe", "dangerous"],
        ["It is fine to travel along the road.", "The road poses a hazard."],
    ),
]


def test(m):
    rows = []
    for i, (items, old, goals, candidates) in enumerate(roles + fresh):
        suffix = {1: " request", 2: " session"}.get(i, "")

        def phrase(item, state):
            return f"The {item}{suffix} is {state}."

        source = phrase(items[-1], old)
        for j, goal in enumerate(goals):
            names = candidates[::-1] if i % 2 else candidates
            before = m.work
            with Runtime(m) as r:
                pairs = []
                for item in items[:2]:
                    a, b = phrase(item, old), phrase(item, goal)
                    pairs.append((a, b))
                    r.remember(a)
                    r.remember("Correction: " + b)
                pred = r.choose(source, names, policy="guarded")
                cost = {k: v - before[k] for k, v in m.work.items()}
                shipped = r.choose(source, names)
                back = m.work
                # Each control could be computed from the same seven inputs.
                # Re-read independently, sharing these states across all baseline readouts.
                x = m._capture([s for pair in pairs for s in pair] + [source, *names])
                costs = {k: v - back[k] for k, v in m.work.items()}
                assert cost == costs and cost["prefills"] == 7

                def last(s):
                    return unit(x[s][:, 0])

                a = last(source)
                ds = np.stack([last(b) - last(p) for p, b in pairs])
                mean = unit(ds.mean(0))

                def choose(f):
                    scores = [float(f(name)) for name in names]
                    if abs(scores[0] - scores[1]) < 1e-7:
                        return None
                    return names[int(np.argmax(scores))]

                def align(s):
                    return (unit(last(s) - a) * mean).sum(-1)

                rows.append(
                    dict(
                        group="previous" if i < 3 else "fresh",
                        id=i,
                        expected=candidates[j],
                        online=pred.answer,
                        reason=pred.reason,
                        default=shipped.answer,
                        single=choose(lambda s: align(s)[1]),
                        mean=choose(lambda s: align(s).mean()),
                        after_only=choose(
                            lambda s: np.mean(
                                [(last(s) * last(b)).sum(-1) for p, b in pairs]
                            )
                        ),
                        reverse=choose(lambda s: -align(s).mean()),
                        cost=cost,
                    )
                )
    return rows


if __name__ == "__main__":
    with from_pretrained(sys.argv[1]) as m:
        print(json.dumps(test(m), indent=2))
