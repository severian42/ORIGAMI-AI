"""Measure one frozen receiver. Labels are kept out of every policy invocation."""

import sys, time, random
from pathlib import Path
import numpy as np
from acquire import guard
from tasks15 import events, rows, wino
from origami.evolve.correction import (
    CorrectionPolicy,
    ReceiverCorrector,
    parse_record,
    _choose,
    _request,
    _ACTIONS,
    _CHECKED,
    digest,
    _read,
    _atomic,
)
from origami.evolve.correction_mlx import batches, Tap, mx
from origami.evolve.nexus import _file


def make_inputs(previous, parquet):
    data = _read(previous / "audit/qwen/panel.json")["inputs"]
    return dict(
        main=rows(events("test")),
        explicit=rows(events("test", "explicit")),
        external=wino(parquet),
        guards=data["copy"] + data["guards"],
    )


def measure(n, policy, prompts, root, then):
    report = [None] * len(prompts)
    costs = dict(prefix=0, tail=0, decode=0, outputs=0, checks=0)
    start = time.monotonic()
    for j, batch in enumerate(batches(n, prompts)):
        guard(root, start)
        t = Tap(n, batch)
        scores = policy.signals(t.x)
        native = t.finish(t.branch(np.zeros(len(batch)), check=j == 0))
        tags = list(_ACTIONS)
        requests = []
        treatments = {}
        for i, k in enumerate(t.idx):
            values = {m: float(v[i]) for m, v in scores.items()}
            pair = parse_record(prompts[k])[0]
            requests.append(
                {
                    m: _request(
                        m, pair, values, policy, native[i] if m in _CHECKED else None
                    )
                    for m in tags
                }
            )
        # Every ordinary policy consumes just its own requested dose. The other
        # branches are additional cost incurred for observational comparisons.
        if len(batch) != 1:
            raise ArithmeticError("Expected singleton serving")
        needed = {v[0] for v in requests[0].values()} - {0}
        for key in sorted(needed):
            treatments[str(key)] = t.finish(t.branch([key] * len(batch)))
        primary = [row["paired"][0] for row in requests]
        for k in ("rotate", "score"):
            if primary[0]:
                treatments[k] = t.finish(
                    t.branch(primary, rotate=k == "rotate", score=k == "score")
                )
        if j % 48 == 0:
            direct = t.finish(t.branch(primary))
            restored = t.finish(t.branch(np.zeros(len(batch))))
            if native != restored:
                raise ArithmeticError("Cache did not restore")
        if j and j % 256 == 0:
            print("audit rows", j, round(time.monotonic() - start, 1), flush=True)
        for i, k in enumerate(t.idx):
            decisions = {}
            bank = dict({"0": native[i]}, **{a: v[i] for a, v in treatments.items()})
            for m, req in requests[i].items():
                code = m if req[0] and m in ("rotate", "score") else str(req[0])
                cand = bank[code]
                choice, operation = _choose(m, req, native[i], cand)
                if j % 48 == 0 and m == "paired" and choice != direct[i]:
                    raise ArithmeticError("Policy and direct path diverged")
                decisions[m] = dict(
                    request=req,
                    action=operation,
                    branch=code if operation == "intervene" else "0",
                )
            report[k] = dict(
                prompt=digest(prompts[k]),
                features=t.x[i].tolist(),
                actions=decisions,
                bank=bank,
            )
        costs["prefix"] += t.work
        costs["tail"] += t.tail_count
        costs["outputs"] += t.outputs
        costs["decode"] += t.decode_count
        if j == 0:
            costs["checks"] += t.work
        guard(root, then)
    return dict(predictions=report, cost=costs, seconds=time.monotonic() - start)


def latency(controller, prompts, records):
    start = time.monotonic()
    indexes = list(range(len(prompts)))
    random.Random(4957).shuffle(indexes)
    indexes = indexes[:24]
    timings = []
    modes = ["native", "paired", "ridge", "guarded", "ridge_guarded", "validity"]
    for j, i in enumerate(indexes):
        item = records[i]
        for method in modes[j % len(modes) :] + modes[: j % len(modes)]:
            t = time.monotonic()
            if method == "native":
                answer = controller._runner.generate([prompts[i]], tokens=6)[0]
                out = dict(answer=answer, continuations=1)
            else:
                out = controller.answer(prompts[i], method=method)
            dt = time.monotonic() - t
            opt = item["actions"][method]
            expected = item["bank"][opt["branch"]]["text"]
            timings.append(
                dict(
                    i=i,
                    method=method,
                    seconds=dt,
                    result=out,
                    identical=out["answer"] == expected,
                )
            )
    return dict(seconds=time.monotonic() - start, rows=timings)


def run(root, previous, parquet, name, path):
    then = time.monotonic()
    mx.set_cache_limit(640 * 2**20)
    work = root / "audit" / name
    work.mkdir(parents=True, exist_ok=False)
    group = name.split("-")[0]
    inputs = make_inputs(previous, parquet)
    if not (root / "inputs.json").exists():
        _atomic(root / "inputs.json", inputs)
    if _read(root / "inputs.json") != inputs:
        raise ValueError("Mismatched panels")
    stamp = digest(inputs)
    prompts = {k: [row["prompt"] for row in v] for k, v in inputs.items()}
    for v in prompts.values():
        if len(set(v)) != len(v):
            raise ValueError("Duplicate prompt within panel")
    if any(parse_record(q) is not None for q in prompts["guards"]):
        raise ValueError("Guard in scope")
    if name.endswith("-base"):
        with ReceiverCorrector(path) as c:
            out = [c._runner.generate([p], tokens=6)[0] for p in prompts["main"]]
            _atomic(
                work / "base.json",
                dict(
                    model=c._runner.n.profile,
                    inputs=stamp,
                    answers=out,
                    seconds=time.monotonic() - then,
                ),
            )
        return
    source = previous / name
    model = root / "calibrate" / name / "control.json"
    with ReceiverCorrector(path, checkpoint=source, policy=model) as c:
        n = c._runner.n
        training = _read(source / "run.json")["data"]
        seen = {
            digest(r["prompt"])
            for section in ("teach", "dev")
            for ev in training[section]
            for r in ev["rows"]
        }
        seen.update(digest(r["prompt"]) for r in training["rehearsal"])
        for panel, v in prompts.items():
            if (seen | c._policy.seen) & {digest(p) for p in v}:
                raise ValueError("Data overlap")
        for tag in ("main", "explicit", "external"):
            result = measure(n, c._policy, prompts[tag], root, then)
            _atomic(
                work / (tag + ".json"),
                dict(
                    inputs=stamp,
                    policy=_file(model),
                    state=n.fold.identifier(),
                    **result,
                ),
            )
            if tag == "main":
                standalone = latency(c, prompts[tag], result["predictions"])
                _atomic(work / "live.json", standalone)
                if not all(v["identical"] for v in standalone["rows"]):
                    raise ArithmeticError("Independent execution diverged")
                print(
                    "single checks",
                    name,
                    sum(v["identical"] for v in standalone["rows"]),
                    len(standalone["rows"]),
                    flush=True,
                )
            print(name, tag, len(prompts[tag]), round(result["seconds"], 1), flush=True)
        # Directly measure out-of-scope behavior. Both runs use the same batch shapes.
        original = [c._runner.generate([p], tokens=6)[0] for p in prompts["guards"]]
        if not all(parse_record(p) is None for p in prompts["guards"]):
            raise ValueError("Routing mismatch")
        repeat = [c.answer(p, method="guarded")["answer"] for p in prompts["guards"]]
        if original != repeat:
            raise ArithmeticError("Control drift")
        if n.fold.identifier() != c._stamp:
            raise ArithmeticError("Active weight fingerprint changed")
        _atomic(
            work / "receipt.json",
            dict(
                state=c._stamp,
                model=n.profile,
                policy=_file(model),
                inputs=stamp,
                guard=original,
                repeat=repeat,
                seconds=time.monotonic() - then,
                peak=mx.get_peak_memory(),
            ),
        )
        print("done", name, round(time.monotonic() - then, 2), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *sys.argv[4:6])
