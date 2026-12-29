"""Only a locked pair of searches can open test labels. No parameter selection."""

import sys, time
from pathlib import Path
import numpy as np
from inputs import (
    get,
    check,
    setup,
    load,
    write,
    verify_file,
    file_hash,
    measure,
    predict,
    MODELS,
)
from origami.nexus.isolation import panel
from origami.nexus.experience import key

CELLS = dict(familiar=180, new_a=180, new_b=180, cold_a=48, cold_b=48, old=88)


def aligned(sealed):
    by = {c: [r for r in sealed if r["cell"] == c] for c in CELLS}
    check(
        {k: len(v) for k, v in by.items()} == CELLS
        and len(sealed) == sum(CELLS.values())
    )

    def identities(c):
        return [
            (
                r["skill"],
                r["group"].removeprefix(c + "-"),
                [q["answer"] for q in r["cases"]],
            )
            for r in by[c]
        ]

    check(
        identities("new_a") == identities("new_b") == identities("familiar")
        and identities("cold_a") == identities("cold_b")
    )
    bundles = []
    for cells in (("new_a", "new_b"), ("cold_a", "cold_b"), ("old",)):
        for pair in zip(*(by[c] for c in cells), strict=True):
            first = pair[0]
            cases = [
                dict(
                    answer=case["answer"], views=[r["cases"][j]["prompt"] for r in pair]
                )
                for j, case in enumerate(first["cases"])
            ]
            bundles.append(
                dict(
                    group=first["group"], role="test", skill=first["skill"], cases=cases
                )
            )
    return bundles


def score(source, fresh, policies, out):
    pins = load(policies / "fit.lock")
    check(set(pins) == {n + end for n in MODELS for end in (".json", "-private.json")})
    for f in pins:
        verify_file(policies / f, pins)
    for n in MODELS:
        check(
            load(policies / (n + ".json"))["features"]
            == file_hash(fresh / n / "features.npz")
        )
    out.mkdir(mode=0o700)
    rows = get(fresh, "sealed")
    bundles = aligned(rows)
    flat = [c for r in rows for c in r["cases"]]
    repeats = get(fresh, "repeat")
    prompts = [c["prompt"] for c in flat + repeats]
    check(len(set(map(key, prompts))) == len(prompts))
    family = np.repeat([r["skill"] for r in rows], 2)
    cell = np.repeat([r["cell"] for r in rows], 2)
    y = np.array([1 if c["answer"] == "yes" else -1 for c in flat + repeats])
    metrics = {}
    for name in MODELS:
        fit = load(policies / (name + ".json"))
        model, make, groups, answers, read, truth, meta = setup(source, fresh, name)
        check(fit["bank"] == meta["bank"] and fit["identity"] == meta["model"])
        index = {key(g[0]): i for i, g in enumerate(groups)}
        order = np.array([index[c["origin"]] for c in repeats])
        check(
            sorted(order) == list(range(216))
            and all(
                answers[groups[j][0]] == c["answer"]
                for j, c in zip(order, repeats, strict=True)
            )
        )
        t = time.perf_counter()
        bank = measure(prompts, read, model.weights)
        xa, ba, ya, da = panel(model._anchors, model.weights)
        assembly = time.perf_counter() - t
        raw = dict(family=family, cell=cell, y=y, order=order, old_y=ya)
        cost = {}
        for budget, arms in fit["arms"].items():
            for kind, arm in arms.items():
                tag = budget + "_" + kind
                t = time.perf_counter()
                raw[tag] = predict(arm, bank)
                raw["anchors_" + tag] = predict(arm, (xa, ba, da))
                elapsed = time.perf_counter() - t
                selected = [a["index"] for a in arm["queries"]]
                raw["selected_" + tag] = np.array(selected, dtype=int)
                total = elapsed + assembly + arm["seconds"]
                cost[tag] = dict(
                    queries=len(selected),
                    checks=6 * len(selected),
                    fit=arm["seconds"],
                    score=elapsed,
                    assembly=assembly,
                    total=total,
                )
                check(len(set(selected)) == len(selected) <= int(budget))
        replay = make().restore(policies / (name + "-private.json"), sha256=fit["pin"])
        before = time.perf_counter()
        single = np.array([replay.decide(p).margin for p in prompts])
        public = time.perf_counter() - before
        np.testing.assert_allclose(single, raw["8_transfer"], rtol=0, atol=1e-8)
        np.testing.assert_array_equal(np.sign(single), np.sign(raw["8_transfer"]))
        audit = None
        if fit["receipt"]["decision"] == "discover_views":
            truth.update({c["prompt"]: c["answer"] for c in flat})
            t = time.perf_counter()
            audit = replay.qualify(bundles)
            audit_time = time.perf_counter() - t
            check(audit["incidents"] == 316 and audit["pairs"] == 544)
            if not audit["passed"]:
                try:
                    replay.save(out / (name + "-blocked.json"), serving=True)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Unqualified deployment")
            replay.undo()
            np.testing.assert_allclose(
                [replay.decide(p).margin for p in prompts],
                raw["8_static"],
                rtol=0,
                atol=1e-8,
            )
        else:
            audit_time = 0.0
        np.savez_compressed(out / (name + ".npz"), **raw)
        metrics[name] = dict(
            audit=audit,
            audit_seconds=audit_time,
            public_seconds=public,
            cost=cost,
            runs=meta["runs"],
        )
        print(
            name,
            "approved",
            audit and audit["passed"],
            "maximum seconds",
            max(v["total"] for k, v in cost.items() if k.startswith("8_")),
            flush=True,
        )
    write(out / "metrics.json", metrics)
    write(out / "results.lock", {p.name: file_hash(p) for p in out.iterdir()})


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
