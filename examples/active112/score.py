"""Score only after the two model fits are pinned. No selection on this panel."""

import argparse, time
from pathlib import Path
import numpy as np
from evidence import (
    check,
    get,
    open_study,
    predict,
    measure,
    load,
    write,
    file_hash,
    MODELS,
    verify_file,
)
from origami.nexus.isolation import panel

CELLS = ("tasks", "language", "cold", "protected")
FIELDS = ("n", "correct", "pairs", "fix", "loss", "prior_loss", "full_loss", "ties")


def counts(y, b, full, prior, m):
    f = b * y > 0
    h = m * y > 0
    check(not np.any(h & ~f & (full * y <= 0)) and not np.any(~h & f & (full * y > 0)))
    return [
        len(y),
        int(h.sum()),
        int(h.reshape(-1, 2).all(1).sum()),
        int((h & ~f).sum()),
        int((~h & f).sum()),
        int((~h & (prior * y > 0)).sum()),
        int((~h & (full * y > 0)).sum()),
        int((m == 0).sum()),
    ]


def evaluate(name, model, make, truth, read, results, rows, fit, path, audit):
    prompts = [c["prompt"] for g in rows for c in g["cases"]]
    y = np.array([1 if c["answer"] == "yes" else -1 for g in rows for c in g["cases"]])
    bank = measure(prompts, read, model.weights)
    x, b, d = bank
    prior = b + model._isolation.strength(x) * d
    family = np.repeat([g["skill"] for g in rows], 2)
    split = np.repeat([g["panel"] for g in rows], 2)
    check(len(set(prompts)) == len(prompts))
    labels = dict(zip(prompts, ["yes" if yy == 1 else "no" for yy in y], strict=True))
    raw = dict(y=y, family=family, split=split)
    output = dict(
        cells={k: sorted(set(family[split == k].tolist())) for k in CELLS},
        budgets={},
        seconds={},
        protection={},
        cost={},
    )
    xa, ba, ya, da = panel(model._anchors, model.weights)
    old = ba + model._isolation.strength(xa) * da
    for budget, arms in fit["arms"].items():
        table = output["budgets"][budget] = {}
        paid = output["cost"][budget] = {}
        protected = output["protection"][budget] = {}
        for kind, arm in arms.items():
            t = time.perf_counter()
            m = predict(arm, bank)
            spent = time.perf_counter() - t
            paid[kind] = dict(
                queries=len(arm["queries"]), seconds=arm["seconds"], scoring=spent
            )
            raw[budget + "_" + kind] = m
            c = predict(arm, (xa, ba, da))
            protected[kind] = int(np.sum((old * ya > 0) & (c * ya <= 0)))
            table[kind] = {
                str(g): counts(
                    y[family == g],
                    b[family == g],
                    (b + d)[family == g],
                    prior[family == g],
                    m[family == g],
                )
                for g in sorted(set(family))
            }
    if audit:
        replay = make().restore(path, sha256=fit["pin"])
        m = raw["8_consequence"]
        single = np.array([replay.decide(p).margin for p in prompts])
        np.testing.assert_allclose(m, single, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(np.sign(m), np.sign(single))
        truth.update(labels)
        approval = replay.qualify(rows)
        for k in sorted(set(family)):
            table = output["budgets"]["8"]["consequence"][k]
            check(
                table[1] == approval["scores"][k]["candidate"]["correct"]
                and table[5] == approval["scores"][k]["prior_losses"]
            )
        if not approval["passed"]:
            try:
                replay.save(results / (name + "-blocked.json"), serving=True)
            except ValueError as e:
                check("qualification" in str(e))
            else:
                raise AssertionError("Rejected version exported")
        write(results / (name + "-qualification.json"), approval)
        replay.undo()
        np.testing.assert_allclose(
            prior, [replay.decide(p).margin for p in prompts], rtol=0, atol=1e-8
        )
        output.update(passed=approval["passed"], reasons=approval["reasons"])
    np.savez_compressed(results / (name + ".npz"), **raw)
    return output


def score(source, fresh, policies, out, pilot=False):
    out.mkdir(mode=0o700)
    pins = load(policies / "fit.lock")
    check(set(pins) == {k + s for k in MODELS for s in (".json", "-private.json")})
    for k in pins:
        verify_file(policies / k, pins)
    if pilot:
        rows = [
            dict(g, panel=k)
            for k, file in [("tasks", "novel"), ("language", "intent")]
            for g in get(fresh, file)
        ]
    else:
        rows = get(fresh, "sealed")
    metrics = {}
    for name in MODELS:
        fit = load(policies / (name + ".json"))
        model, make, pool, answers, read, truth, meta = open_study(
            source, fresh, name, pilot=pilot
        )
        check(
            fit["bank"] == meta["bank"]
            and fit["identity"] == meta["model"]
            and pilot == fit["pilot"]
        )
        res = evaluate(
            name,
            model,
            make,
            truth,
            read,
            out,
            rows,
            fit,
            policies / (name + "-private.json"),
            not pilot,
        )
        metrics[name] = res
        res.update(
            disputes=fit["disputes"],
            setup=fit["setup"],
            total=fit["seconds"],
            pool=len(pool),
            runs=meta["runs"],
        )
        print(name, fit["disputes"], res.get("passed"))
        for k in ("tasks", "language", "cold", "protected"):
            if not res["cells"][k]:
                continue
            print(
                k,
                " ".join(
                    a + "=" + str(z[3]) + "/" + str(z[4])
                    for a, t in res["budgets"]["8"].items()
                    if not a.startswith("seed")
                    for z in [np.sum([t[j] for j in res["cells"][k]], axis=0)]
                ),
            )
    write(out / "metrics.json", metrics)
    write(out / "results.lock", {p.name: file_hash(p) for p in out.iterdir()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "fresh", "policies", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    score(**vars(p.parse_args()))
