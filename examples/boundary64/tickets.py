"""Pairwise policy reviews in a small synthetic dispatch system."""

from itertools import product
from random import Random
from pathlib import Path
import argparse
from origami import BoundaryDiscovery


def cases(kind, offset):
    pool = []
    checks = []
    outcomes = {}
    for h in range(2):
        for i, (u, v, w, x) in enumerate(product(range(2), repeat=4)):
            y = u ^ w ^ x
            for a, b in [(x, u)] if h else product(range(2), repeat=2):
                description = " ".join(
                    t[j]
                    for j, t in zip(
                        [u, v, w, x, a, b],
                        [
                            ("red", "green"),
                            ("express", "standard"),
                            ("mail", "walkin"),
                            ("silver", "gold"),
                            ("north", "south"),
                            ("regular", "rush"),
                        ],
                    )
                )
                action = "open" if not y else "close"
                ref = offset + h * 100 + i
                p = (
                    f"{action} dispatch ticket {ref}. {description}.",
                    f"Please {action} dispatch ticket {ref}. Details: {description}.",
                )
                change = {
                    "wording": False,
                    "rule": bool(u and v),
                    "exception": bool(w and a),
                }[kind]
                was = y ^ int(kind == "exception" and u and v)
                outcomes[p] = ("AB"[was], "AB"[was ^ change])
                (checks if h else pool).append(p)
    Random(31).shuffle(pool)
    return pool, checks, outcomes


def run(model, path, backend):
    source = []
    rng = Random(713)
    for i in range(24):
        desc = " ".join(
            rng.choice(x)
            for x in [
                ("red", "green"),
                ("express", "standard"),
                ("mail", "walkin"),
                ("silver", "gold"),
                ("north", "south"),
                ("regular", "rush"),
            ]
        )
        source.append(
            tuple(
                (
                    f"{act} dispatch ticket {i}. {desc}."
                    if i % 2
                    else f"Please {act} dispatch ticket {i}. Details: {desc}."
                )
                for act in ("open", "close")
            )
        )

    def verify(p, y):
        return ("open" if y == "A" else "close") in p.split()

    verified = {}

    def review(a, b):
        return verified[a, b]

    query = ["open dispatch ticket 901. green standard mail gold south regular."]
    with BoundaryDiscovery(model, backend=backend) as r:
        r.fit(source, verify=verify)
        for j, name in enumerate(("wording", "rule", "exception")):
            pool, checks, truth = cases(name, 200 + 200 * j)
            verified.update(truth)
            result = r.update(pool, checks=checks, review=review, budget=24)
            print(
                name,
                {
                    k: result[k]
                    for k in (
                        "kind",
                        "discord",
                        "versions",
                        "action",
                        "changed",
                        "estimated",
                        "gain",
                        "false_changes",
                    )
                },
                flush=True,
            )
        r.save(path)
        final = r.predict(query, trace=True)
        print(final)
    with BoundaryDiscovery(model, backend=backend) as r:
        r.restore(path, verify=verify, review=review)
        assert r.predict(query, trace=True) == final
        assert r.rollback() == 2
        print("Replay and rollback verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    run(a.model, a.out, a.backend)
