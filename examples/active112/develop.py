"""Choose one common adjustment width on archived 11.1 observations only."""

import argparse, time
from pathlib import Path
import numpy as np
from origami.nexus.discovery import Investigation, anchors
from evidence import open_study, measure, MODELS, get, write

WIDTHS = (0.25, 0.10, 0.45, 0.70)


def develop(source, archive, out):
    start = time.monotonic()
    details = {}
    for name in MODELS:
        model, _, pool, answers, read, _, _ = open_study(
            source, archive, name, pilot=True
        )
        w = model.weights
        prior = model._isolation
        protected = anchors(model._anchors, w)
        history = get(archive, "changed")
        outside = get(archive, "novel") + get(archive, "intent")
        x, b, d = measure(pool, read, w)
        ext = [c for g in outside for c in g["cases"]]
        xe, be, de = measure([c["prompt"] for c in ext], read, w)
        ye = np.array([1 if c["answer"] == "yes" else -1 for c in ext])
        y = np.array([1 if answers[p] == "yes" else -1 for p in pool])
        splits = [(np.arange(len(pool)), (xe, be, de, ye))]
        groups = np.repeat(np.arange(len(history)), 2)
        for part in range(3):
            mask = groups % 3 == part
            splits.append((np.flatnonzero(~mask), (x[mask], b[mask], d[mask], y[mask])))
        for rule in ("consequence", "uncertainty", "variance", "diversity", "random"):
            for h in WIDTHS:
                counter = []
                for keep, (xt, bt, dt, yt) in splits:
                    active = Investigation(
                        (x[keep], b[keep], d[keep]), prior, protected, width=h
                    )
                    rng = np.random.default_rng(112)
                    for _ in range(8):
                        i = active.choose(rule, rng=rng)
                        if i is None:
                            break
                        active.observe(i, answers[pool[keep[active.ids[i]]]])
                    base = bt * yt > 0
                    ok = (bt + active.policy().strength(xt) * dt) * yt > 0
                    counter.append([int((ok & ~base).sum()), int((~ok & base).sum())])
                details.setdefault(rule, {}).setdefault(str(h), {})[name] = counter
    util = {
        str(h): sum(
            a - 2 * b
            for rule in details.values()
            for checks in rule[str(h)].values()
            for a, b in checks
        )
        for h in WIDTHS
    }
    choice = max(WIDTHS, key=lambda h: util[str(h)])
    print(util, choice)
    write(
        out,
        dict(
            records=details, score=util, width=choice, seconds=time.monotonic() - start
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "archive", "out"):
        p.add_argument(arg, type=Path)
    develop(**vars(p.parse_args()))
