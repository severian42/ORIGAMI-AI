"""Select and pin all receivers without any evaluation labels."""

import sys, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
from inputs import setup, measure, check, classifier, write, file_hash, MODELS
from origami.nexus.discovery import Investigation, anchors, preserve
from origami.nexus.invariant import Inquiry, ViewGeometry, contact
from origami.nexus.isolation import Isolation

clock = time.perf_counter
SIZES = (4, 8, 16)


def run(model, groups, review):
    start = clock()
    w = model.weights
    parent = model._isolation
    records = model._anchors
    bank = measure([p for row in groups for p in row], model.read, w)
    shield = anchors(records, w)
    common = clock() - start
    table = {k: {} for k in SIZES}

    def ask(i):
        a = review(tuple(groups[i]))
        for p in groups[i]:
            check(
                model.verify(p, a) is True
                and model.verify(p, "no" if a == "yes" else "yes") is False
            )
        return a

    def build(**opts):
        start = clock()
        g = ViewGeometry(bank, groups, parent, opts.pop("protected", shield), **opts)
        return g, clock() - start

    g, cost = build()
    plain, cheap = build(penalty=0)

    def put(k, method, p, trace, seconds, **fields):
        t = clock()
        test = preserve(records, w, p, parent)
        table[k][method] = dict(
            policy=asdict(p),
            queries=list(trace),
            protection=test,
            seconds=seconds + clock() - t,
            **fields,
        )

    for k in SIZES:
        for key, policy in (
            ("static", parent),
            ("full", Isolation("scalar", 1.0)),
            ("frozen", Isolation("scalar", 0.0)),
        ):
            put(k, key, policy, [], 0.0)
    start = clock()
    orig = Investigation(bank, parent, shield)
    queries = []
    for k in SIZES:
        while len(queries) < k:
            j = orig.choose()
            if j is None:
                break
            i = int(g.rows[orig.ids[j]])
            a = ask(i)
            orig.observe(j, a)
            orig.available[g.rows[orig.ids] == i] = False
            queries.append(dict(index=i, outcome=a, view=int(orig.ids[j])))
        put(k, "active112", orig.policy(), queries, common + clock() - start)

    for method in (
        "transfer",
        "augment",
        "variance",
        "uncertainty",
        "random",
        *(f"seed{i}" for i in range(114, 123)),
    ):
        geom, c = (plain, cheap) if method == "augment" else (g, cost)
        rule = (
            "transfer"
            if method == "augment"
            else "random" if method.startswith("seed") else method
        )
        rng = np.random.default_rng(
            int(method[4:]) if method.startswith("seed") else 113
        )
        start = clock()
        active = Inquiry(geom)
        spent = common + c + clock() - start
        for k in SIZES:
            start = clock()
            while len(active.trace) < k:
                i = active.choose(rule, rng=rng)
                if i is None:
                    break
                active.observe(i, ask(i))
            spent += clock() - start

            def fit(title, space, extra=0.0, single=False):
                t = clock()
                p, detail = space.solution(active.labels, single=single)
                abstain = p is None
                if p is None:
                    p = parent
                audit = contact(bank, g, active.labels, p)
                if title == "transfer":
                    saved = preserve(records, w, p, parent)
                    if (
                        audit["avoidable_losses"]
                        or saved["losses"]
                        or saved["max_drift"] > 1e-7
                    ):
                        p = parent
                        abstain = True
                put(
                    k,
                    title,
                    p,
                    active.trace,
                    spent + extra + clock() - t,
                    fit=detail,
                    contact=audit,
                    abstained=abstain,
                )

            fit(method, geom)
            if method == "transfer":
                fit("no_penalty", plain, cheap)
                fit("one_view", plain, cheap, single=True)
                fit("shuffled", *build(shuffle=True))
                fit("unprotected", *build(protected=[]))
            if method in ("transfer", "uncertainty"):
                t = clock()
                events = [
                    dict(index=int(j), outcome=a)
                    for i, a in active.labels.items()
                    for j in np.flatnonzero(g.rows == i)
                ]
                ridge = classifier(records, w, bank, events)
                table[k]["ridge_" + method] = dict(
                    **ridge, queries=list(active.trace), seconds=spent + clock() - t
                )
    return dict(
        arms=table,
        eligible=len(g.units),
        disagreements=len(g.ids),
        common=common,
        geometry=cost,
        anchors=len(shield),
    )


def fit(source, fresh, out):
    out.mkdir(mode=0o700)
    for name in MODELS:
        start = clock()
        model, make, groups, answers, _, _, meta = setup(source, fresh, name)
        prep = clock() - start

        def review(row):
            return answers[row[0]]

        t = clock()
        record = run(model, groups, review)
        record.update(
            preparation=prep,
            experiment=clock() - t,
            bank=meta["bank"],
            features=file_hash(fresh / name / "features.npz"),
            identity=model.identity,
        )
        primary = record["arms"][8]["transfer"]
        t = clock()
        summary = model.discover_views(groups, review=review, limit=8)
        record.update(receipt=summary, public_time=clock() - t)
        check(
            summary["trace"] == primary["queries"]
            and asdict(model._isolation) == primary["policy"]
        )
        path = out / (name + "-private.json")
        record["pin"] = model.save(path)
        restored = make().restore(path, sha256=record["pin"])
        check(restored.history == model.history)
        write(out / (name + ".json"), record)
        print(
            name,
            record["eligible"],
            summary["decision"],
            summary.get("protection"),
            record["public_time"],
            flush=True,
        )
    write(out / "fit.lock", {p.name: file_hash(p) for p in out.glob("*.json")})


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))
