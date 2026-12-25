"""A bounded, cumulative instruction experiment. The simulator interprets the phrases."""

import random, argparse
from pathlib import Path
from origami.evolve import identify_system
from systems import save


def kiosk(w):
    # Six pages. The application exposes a single indicator light.
    v = 0
    for p in w:
        if p == "next":
            v = (v + 1) % 6
        elif p == "back":
            v = (v - 1) % 6
        elif p == "start":
            v = 0
        elif p == "skip ahead two":
            v = (v + 2) % 6
        elif p == "go to the first page in this pair":
            v = 2 * (v // 2)
        elif p == "mirror the page order":
            v = 5 - v
        elif p == "go to the last page":
            v = 5
        else:
            raise ValueError(p)
    return int(v in (1, 2, 4))


def level(w):
    value = 0.0
    for p in w:
        if p == "up":
            value = 0.75 * value + 0.25
        elif p == "down":
            value = 0.60 * value
        elif p == "center":
            value = 0.5
        elif p == "square the setting":
            value = value**2
        elif p == "reverse the scale":
            value = 1.0 - value
        elif p == "use the lower quarter":
            value = 0.25
        elif p == "soften the high end":
            value = value * (2 - value)
        else:
            raise ValueError(p)
    return value


def independent(task, w):
    if task == "kiosk":
        pages = [
            "next",
            "back",
            "start",
            "skip ahead two",
            "go to the first page in this pair",
            "mirror the page order",
            "go to the last page",
        ]
        table = (
            (1, 2, 3, 4, 5, 0),
            (5, 0, 1, 2, 3, 4),
            (0,) * 6,
            (2, 3, 4, 5, 0, 1),
            (0, 0, 2, 2, 4, 4),
            (5, 4, 3, 2, 1, 0),
            (5,) * 6,
        )
        z = 0
        for s in w:
            z = table[pages.index(s)][z]
        return [0, 1, 1, 0, 1, 0][z]
    actions = {
        "up": (0.25, 0.75, 0),
        "down": (0, 0.6, 0),
        "center": (0.5, 0, 0),
        "square the setting": (0, 0, 1),
        "reverse the scale": (1, -1, 0),
        "use the lower quarter": (0.25, 0, 0),
        "soften the high end": (0, 2, -1),
    }
    z = 0.0
    for s in w:
        a, b, c = actions[s]
        z = a + z * (b + z * c)
    return z


def run(task, func, base, lessons):
    rng = random.Random(4027)
    m = identify_system(base, func, budget=2400)
    print(task, m.explain())
    out = dict(training=m.report, rounds=[])
    if not m.accepted:
        return out
    for batch in lessons:
        parent = m
        trial = m.ground(batch, observe=func, budget=800)
        m = trial.model
        row = dict(report=trial.report)
        out["rounds"].append(row)
        if not trial.accepted:
            print("Abstained", trial.report["reasons"])
            return out
        # All independent sequences are longer than the language checks.
        new = [rng.choices(m.symbols, k=48) for _ in range(256)]
        old = [rng.choices(parent.symbols, k=48) for _ in range(256)]
        y = [independent(task, w) for w in new]
        pred = m.predict_many(new)
        a = parent.predict_many(old)
        b = m.predict_many(old)
        changed = sum(abs(left - right) > 1e-8 for left, right in zip(a, b))
        hits = sum(abs(x - z) < 1e-7 for x, z in zip(y, pred))
        row.update(
            new=new,
            pred=pred,
            y=y,
            old=old,
            parent=a,
            child=b,
            changed=changed,
            hits=hits,
            actions=m.operations(),
        )
        print(batch, trial.report["calls"], hits, changed)
    altered = [(a, b) for a, b in zip(*lessons)]
    swaps = []
    for p, q in altered:
        for prefix in [[], *[[a] for a in base]]:
            ab = prefix + [p, q]
            ba = prefix + [q, p]
            y = independent(task, ab), independent(task, ba)
            if abs(y[0] - y[1]) > 1e-7:
                swaps.append(dict(a=ab, b=ba, y=y, pred=m.predict_many([ab, ba])))
    out["swaps"] = swaps
    return out


def demo():
    return dict(
        kiosk=run(
            "kiosk",
            kiosk,
            ["next", "back", "start"],
            [
                ["skip ahead two", "go to the first page in this pair"],
                ["mirror the page order", "go to the last page"],
            ],
        ),
        level=run(
            "level",
            level,
            ["up", "down", "center"],
            [
                ["square the setting", "reverse the scale"],
                ["use the lower quarter", "soften the high end"],
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    r = demo()
    if a.save:
        save(a.save, r)
