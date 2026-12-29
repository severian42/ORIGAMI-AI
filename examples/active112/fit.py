"""Only candidates, historical records and an external callback enter acquisition."""

import argparse, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from evidence import open_study, design, check, MODELS, file_hash, write, measure
from origami.nexus.discovery import Investigation, anchors, preserve
from origami.nexus.isolation import isolate, panel, Isolation

SIZES = (0, 4, 8, 16, 32)
METHODS = (
    "consequence",
    "uncertainty",
    "variance",
    "diversity",
    "random",
    "plain",
    "rotated",
    "unprotected",
)


def classifier(records, w, bank, events):
    x, b, y, d = panel(records, w)
    ids = (b * y > 0) != ((b + d) * y > 0)
    q, s, m = bank
    picked = [r["index"] for r in events]
    x = np.vstack([x[ids], q[picked]])
    b = np.r_[b[ids], s[picked]]
    d = np.r_[d[ids], m[picked]]
    yy = np.r_[y[ids], [1 if r["outcome"] == "yes" else -1 for r in events]]
    labels = np.where((b + d) * yy > 0, 1.0, -1.0)
    center = x.mean(0)
    h = design(x, b, d, center)
    coef = h.T @ np.linalg.solve(h @ h.T + 0.15 * np.eye(len(x)), labels)
    return dict(center=center.tolist(), weights=coef.tolist(), threshold=0.0)


def run(model, prompts, review):
    w = model.weights
    start = time.perf_counter()
    bank = measure(prompts, model.read, w)
    records = model._anchors
    parent = model._isolation
    shield = anchors(records, w)
    setup = time.perf_counter() - start
    table = {}

    def put(k, v, policy, trace, elapsed):
        table.setdefault(k, {})[v] = dict(
            policy=asdict(policy),
            queries=list(trace),
            seconds=elapsed,
            protection=preserve(records, w, policy, parent),
        )

    for k in SIZES:
        for v, p in (
            ("frozen", Isolation("scalar", 0.0)),
            ("full", Isolation("scalar", 1.0)),
            ("static", parent),
        ):
            put(k, v, p, [], 0.0)
    for method in METHODS + tuple("seed" + str(i) for i in range(1, 10)):
        began = time.perf_counter()
        prior = parent
        if method in ("plain", "rotated"):
            prior, receipt = isolate(
                records,
                w,
                metric="plain" if method == "plain" else "shuffle",
                force=True,
            )
            check(receipt["resolved"])
        agent = Investigation(bank, prior, shield if method != "unprotected" else [])
        rule = (
            method
            if method in METHODS[:5]
            else "random" if method.startswith("seed") else "consequence"
        )
        rng = np.random.default_rng(
            112 + (int(method[4:]) if method.startswith("seed") else 0)
        )
        overhead = 0.0
        for k in SIZES:
            while len(agent.trace) < k:
                i = agent.choose(rule, rng=rng)
                if i is None:
                    break
                p = prompts[int(agent.ids[i])]
                a = review(p)
                check(
                    model.verify(p, a)
                    and not model.verify(p, "yes" if a == "no" else "no")
                )
                agent.observe(i, a)
            policy = agent.policy()
            until = time.perf_counter()
            spent = until - began - overhead
            put(k, method, policy, agent.trace, spent)
            check(not agent.reviewed_losses(bank, policy))
            if method != "unprotected":
                check(preserve(records, w, policy, prior)["max_drift"] < 1e-7, method)
            if method in ("consequence", "uncertainty"):
                t = time.perf_counter()
                arm = classifier(records, w, bank, agent.trace)
                arm.update(
                    queries=list(agent.trace), seconds=spent + time.perf_counter() - t
                )
                table[k]["ridge_" + method] = arm
            if method == "consequence":
                start = time.perf_counter()
                twin = Investigation(bank, parent, [])
                for q in agent.trace:
                    ix = int(np.flatnonzero(twin.ids == q["index"])[0])
                    twin.observe(ix, q["outcome"])
                put(
                    k,
                    "same_queries_no_shield",
                    twin.policy(),
                    twin.trace,
                    spent + time.perf_counter() - start,
                )
            overhead += time.perf_counter() - until
    return dict(arms=table, setup=setup, disputes=len(agent.ids))


def fit(source, fresh, out, pilot=False):
    out.mkdir(mode=0o700)
    for name in MODELS:
        model, make, pool, answers, read, _, meta = open_study(
            source, fresh, name, pilot=pilot
        )
        start = time.perf_counter()
        record = run(model, pool, answers.__getitem__)
        record.update(
            seconds=time.perf_counter() - start,
            identity=model.identity,
            bank=meta["bank"],
            pilot=pilot,
        )
        primary = record["arms"][8]["consequence"]
        summary = model.discover(pool, review=answers.__getitem__, limit=8)
        check(
            summary["decision"] == "discover" and summary["trace"] == primary["queries"]
        )
        check(asdict(model._isolation) == primary["policy"])
        path = out / (name + "-private.json")
        record["pin"] = model.save(path)
        restored = make().restore(path, sha256=record["pin"])
        check(restored.history == model.history)
        write(out / (name + ".json"), record)
        print(
            name,
            record["disputes"],
            summary["reviews"],
            summary["protection"],
            record["seconds"],
            flush=True,
        )
    write(out / "fit.lock", {p.name: file_hash(p) for p in out.glob("*.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "fresh", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    fit(**vars(p.parse_args()))
