"""Independent fresh-process evaluation, including a replay through public serving."""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

from origami import EvolveJob
from origami.evolve.continual import identifiers
from origami.evolve.episodes import predict
from origami.evolve.job import _load, _open, _mount, _key
from origami.learning.trainer import normalize
from tasks import rows, NAMES


def program(text):
    # Fixed vocabulary only. No dynamic execution.
    if not text or len(text) > 80 or not 1 <= len(text.split()) <= 3:
        return None
    values = list(range(-7, 8))
    for op in text.split():
        if op == "inc":
            values = [x + 1 for x in values]
        elif op == "double":
            values = [2 * x for x in values]
        elif op == "square":
            values = [x * x for x in values]
        elif op == "neg":
            values = [-x for x in values]
        else:
            return None
    return values


def parser(name, prompt):
    """Reference for this template language only, with privileged grammar."""
    line = prompt.splitlines()[0]
    if name == "reservation":
        return ("drop " if re.search("Cancel|Drop|Call off", line) else "book ") + line[
            -2
        ]
    if name == "recipient":
        return "move " + line[-2]
    if name == "permission":
        target = re.search(r"pickup for ([A-Z])", line)[1]
        return "book " + target if line.endswith(": approved.") else "wait"
    if name in ("invoice", "shipping", "revision"):
        field = dict(invoice="invoice", shipping="destination", revision="latest")[name]
        return field + " " + re.search(field + r": ([A-Z])", line)[1]
    if name == "unary":
        return "double" if "twice" in line else "square"
    if name == "pipeline":
        return (
            "inc double"
            if line.index("increment") < line.index("double")
            else "double inc"
        )
    return "square" if line.endswith(": on.") else "neg"


def verify_oracle(name, items):
    for r in items:
        if parser(name, r["prompt"]) != r["answer"]:
            raise ValueError("Grammar disagrees with task")
        if NAMES.index(name) >= 6:
            assert program(r["answer"]) is not None


def evaluate(model, root):
    start = perf_counter()
    job = EvolveJob.from_json(root / "task.json")
    ledger = _load(root / "journal.json")
    result = job.verify(root)
    assert not job.disabled(root)
    records = {}
    protected = [r["prompt"] for r in job.spec["protected"]]
    seen = identifiers(job.spec)
    for s in job.spec["skills"]:
        name = s["name"]
        fresh = list(rows(NAMES.index(name), "external"))
        for split in (
            fresh,
            s["teach"],
            s["dev"],
            s["practice"],
            s["test"],
            s["probe"],
        ):
            verify_oracle(name, split)
        for r in fresh:
            for key in ("prompt", "group"):
                assert _key([key, normalize(r[key])]) not in seen
        records[name] = dict(items=fresh, arms={}, seconds={})
    with _open(model, result["binding"]["backend"], job.settings) as net:
        assert net.profile == result["binding"]["base"]
        base = net.fold.snapshot()
        for s, e in zip(job.spec["skills"], ledger["events"], strict=True):
            record = records[s["name"]]
            for method in e["order"]:
                net.fold.restore(base)
                tick = perf_counter()
                _mount(net, root / "branches", e, method)
                record["arms"][method] = predict(net, s, record["items"], method)
                record["seconds"][method] = perf_counter() - tick
    replay_start = perf_counter()
    with job.serve(model, root) as serve:
        assert serve(None, protected) == result["protected"]
        for s, r in zip(job.spec["skills"], result["skills"], strict=True):
            name = s["name"]
            record = records[name]
            route = name if name in result["released"] else None
            method = result["released"].get(name, "preserve")
            assert (
                serve(route, [x["prompt"] for x in s["test"]])
                == r["arms"][method]["outputs"]
            )
            tick = perf_counter()
            y = serve(route, [x["prompt"] for x in record["items"]])
            record.update(served=y, live_seconds=perf_counter() - tick, method=method)
            if y != record["arms"][method]:
                raise ValueError("Route replay mismatch")
        assert serve(None, protected) == result["protected"]
    elapsed = perf_counter() - start
    out = dict(
        records=records,
        seconds=elapsed,
        public_replay_seconds=perf_counter() - replay_start,
        protected=result["protected"],
        history=result["history"],
    )
    with (root / "external.json").open("x") as f:
        json.dump(out, f, sort_keys=True)
    print(
        "Verified",
        len(records),
        "routes including base fallbacks",
        round(elapsed, 2),
        "seconds",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("root", type=Path)
    a = p.parse_args()
    evaluate(a.model, a.root)
