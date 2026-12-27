"""Fit with no test access. Score the two recorded readers only after both fits are locked."""

from pathlib import Path
import json, sys
from time import perf_counter as clock
from importlib.metadata import version
import numpy as np
from origami import RelationCase, SemanticEquivalence
from origami.evolve.semantic_reader import (
    banks,
    describe,
    evaluate,
    fit_policy,
    Measurements,
    pair_features,
    DEFAULT,
    PARITY,
)
from origami.evolve.job import _key
from data import fields

METHODS = {
    "orig": DEFAULT,
    "hidden": ("hidden",),
    "response": ("responses",),
    "flat": ("joint_stack", "hidden_stack", "responses_stack", "text_stack"),
    "augmented": ("augmented",),
    "order": ("joint_order", "hidden_order", "text_order", "responses_order"),
    "cpu": ("text", "text_order", "text_stack"),
}


def save(path, value):
    with path.open("x") as f:
        json.dump(dict(report=value, digest=_key(value)), f, allow_nan=False)


def load(path):
    obj = json.loads(path.read_text())
    if _key(obj["report"]) != obj["digest"]:
        raise ValueError("record changed")
    return obj["report"]


def read(data, key):
    return (
        fields()
        if key == "fields"
        else json.loads((data / (key + ".json")).read_text())
    )


def phrasal(rows):
    keys, aux, order = pair_features(rows)
    return Measurements(keys, aux, (), None, order)


def train(r, data):
    splits = [read(data, k) for k in ("teach", "calibrate")]
    t = clock()
    a, b, y, z = r._prepare(
        *[[(RelationCase(**s["case"]), s["label"]) for s in split] for split in splits]
    )
    costs = {"prepare": clock() - t}
    start = r.positions
    t = clock()
    x = r._read(a)
    c = r._read(b)
    costs["read"] = clock() - t
    t = clock()
    bb, cb = banks(x, x), banks(c, x)
    costs["banks"] = clock() - t
    t = clock()
    lex, dev = phrasal(a), phrasal(b)
    ll, dl = banks(lex, lex), banks(dev, lex)
    costs["text"] = clock() - t
    params = {}
    for k, v in METHODS.items():
        t = clock()
        params[k] = fit_policy(
            ll if k == "cpu" else bb, dl if k == "cpu" else cb, y, z, v
        )
        costs[k] = clock() - t
    contract = dict(
        inputs=_key(splits),
        binding=r._binding,
        methods={k: describe(p) for k, p in params.items()},
        positions=r.positions - start,
    )
    weights = {
        k: [p[0][1][-1].tolist(), p[1][1][-1].tolist()] for k, p in params.items()
    }
    contract["weights"] = _key(weights)
    return x, lex, params, contract, costs


def measure_panel(r, records, x, lex, params):
    t = clock()
    cases = [RelationCase(**s["case"]) for s in records]
    rows = r._rows(cases)
    costs = {"prepare": clock() - t}
    t = clock()
    start = r.positions
    query = r._read(rows)
    costs["read"] = clock() - t
    t = clock()
    kb = banks(query, x)
    costs["banks"] = clock() - t
    t = clock()
    lk = banks(phrasal(rows), lex)
    costs["text"] = clock() - t
    margins = {}
    for k, v in METHODS.items():
        t = clock()
        g, d = evaluate(params[k], lk if k == "cpu" else kb, v)
        margins[k] = [g.tolist(), d.tolist()]
        costs[k] = clock() - t
    g, d = margins["orig"]
    margins["mention"] = [g, query.order.tolist()]
    margins["no_direction"] = [g, np.ones(len(g)).tolist()]
    margins["misbound"] = [g, (-np.asarray(d)).tolist()]
    # Permute signs of the joint response with no access to outcomes.
    margins["scrambled"] = [
        g,
        (
            np.asarray(d) * np.random.default_rng(65440).choice([-1, 1], size=len(d))
        ).tolist(),
    ]
    margins["ungated"] = [np.ones(len(g)).tolist(), d]
    return dict(
        margins=margins,
        costs=costs,
        positions=r.positions - start,
        raw=query.responses.tolist(),
        signed=(np.einsum("a,iaj->ij", PARITY, query.responses) / 4).tolist(),
        n=len(records),
        inputs=_key(records),
    )


def main(phase, source, dest, qwen, smol):
    if phase not in ("fit", "audit"):
        raise ValueError("Choose fit or audit")
    root = Path(dest)
    data = Path(source)
    models = dict(qwen=qwen, smol=smol)
    if phase == "audit":
        locked = {k: load(root / (k + "-fit.json")) for k in models}
    for k, m in models.items():
        t = clock()
        with SemanticEquivalence(m, backend="mlx") as r:
            init = clock() - t
            x, lex, params, record, costs = train(r, data)
            if phase == "fit":
                save(
                    root / (k + "-fit.json"),
                    dict(
                        contract=record,
                        costs=costs,
                        setup=init,
                        packages={
                            p: version(p)
                            for p in ("mlx", "mlx-lm", "numpy", "transformers")
                        },
                    ),
                )
                print(k, "sealed", record["positions"], flush=True)
            else:
                if _key(locked[k]["contract"]) != _key(record):
                    raise ValueError("Replay failed")
                report = dict(fit=_key(locked[k]), panels={})
                for key in ("transfer", "fields", "paws"):
                    rows = read(data, key)
                    report["panels"][key] = measure_panel(r, rows, x, lex, params)
                    print(k, key, "evaluated", len(rows), flush=True)
                save(root / (k + "-audit.json"), report)


if __name__ == "__main__":
    main(*sys.argv[1:])
