"""Historical selection only, using paired views from the completed 11.2 study."""

from pathlib import Path
import argparse, time
from inputs import get, check, measure, MODELS, read_bank, write
from evidence import open_study
from diagnostic import variants
from origami.nexus.invariant import geometry, Inquiry
import numpy as np

PENALTIES = (8.0, 0.5, 64.0)
MARGINS = (0.15, 0.35, 0.05)
RULES = ("transfer", "uncertainty", "variance", "random")


def archive(source, past, name):
    fresh = past / "fresh"
    model, *_, read, truth, meta = open_study(source, fresh, name)
    matched, info = read_bank(past / "format" / name / "features.npz")
    check(info["model"] == meta["model"])
    items = get(fresh, "sealed")
    groups = [g for g in items if g["panel"] in ("tasks", "language")]
    original = [
        (c["prompt"], g["skill"], 1 if c["answer"] == "yes" else -1)
        for g in groups
        for c in g["cases"]
    ]
    alternate = variants(fresh)
    linked = []
    for (p, k, y), (q, l, z) in zip(original, alternate, strict=True):
        check((k, y) == (l, z))
        linked.append((p, q, y))
    readers = {p: read for p, q, y in linked}
    readers.update({q: matched for p, q, y in linked})
    old = [c for g in items if g["panel"] == "protected" for c in g["cases"]]
    oldbank = measure([c["prompt"] for c in old], read, model.weights)
    oldy = np.array([1 if c["answer"] == "yes" else -1 for c in old])
    bank = measure(
        [p for row in linked for p in row[:2]], lambda p: readers[p](p), model.weights
    )
    y = np.array([row[-1] for row in linked])
    return model, bank, y, oldbank, oldy


def evaluate(policy, parent, bank, y, oldbank, oldy):
    def hit(p, batch, labels):
        x, b, d = batch
        return (b + p.strength(x) * d) * labels > 0

    a = hit(policy, bank, np.repeat(y, 2))
    b = hit(parent, bank, np.repeat(y, 2))
    gain = int(a.reshape(-1, 4).all(1).sum()) - int(b.reshape(-1, 4).all(1).sum())
    lost = int(sum(b & ~a))
    fixed = int(sum(~b & a))
    old = int(sum(hit(parent, oldbank, oldy) & ~hit(policy, oldbank, oldy)))
    return [gain, lost, fixed, old, 4 * gain + fixed - 2 * lost - 2 * old]


def develop(source, past, out):
    started = time.perf_counter()
    data = {}
    for name in MODELS:
        m, bank, y, history, hy = archive(source, past, name)
        for which in (0, 1):
            mask = (np.arange(len(y)) // 2) % 2 == which
            supports = tuple(v[np.repeat(mask, 2)] for v in bank)
            test = tuple(v[np.repeat(~mask, 2)] for v in bank)
            groups = [(0, 1)] * int(mask.sum())
            for penalty in (*PENALTIES, 0.0):
                g = geometry(
                    m._anchors,
                    m.weights,
                    supports,
                    groups,
                    m._isolation,
                    penalty=penalty,
                )
                for margin in MARGINS:
                    for rule in RULES:
                        a = Inquiry(g, clearance=margin)
                        rng = np.random.default_rng(113)
                        for _ in range(8):
                            choice = a.choose(rule, rng=rng)
                            if choice is None:
                                break
                            a.observe(choice, "yes" if y[mask][choice] > 0 else "no")
                        p, fit = g.solution(a.labels, margin)
                        check(p is not None, "Pilot infeasible")
                        data.setdefault((penalty, margin), []).append(
                            evaluate(p, m._isolation, test, y[~mask], history, hy)
                        )
    scores = {k: sum(z[-1] for z in values) for k, values in data.items()}
    best = max([k for k in scores if k[0] > 0], key=scores.get)
    plain = max([k for k in scores if k[0] == 0], key=scores.get)
    print("Pilot objectives", scores, "selected", best, "plain", plain)
    write(
        out,
        dict(
            width=best[1],
            penalty=best[0],
            plain_width=plain[1],
            seconds=time.perf_counter() - started,
            observations={str(k): v for k, v in data.items()},
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "past", "out"):
        p.add_argument(k, type=Path)
    develop(**vars(p.parse_args()))
