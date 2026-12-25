"""Unlock the external tests only after sealing the complete batch."""

import argparse, random, time
from pathlib import Path
from collections import Counter
import numpy as np
from origami.evolve import ObservationModel
from origami.evolve.observation_plan import plan, run_plan
from origami.evolve.observations import _Access
from systems import read, write, sha, observe, label, CHANNELS, ABC, KINDS
from challenge import ARMS
from worker import reset


def equivalent(s, p):
    seen = set()
    todo = [(0, 0, [])]
    for i, j, word in todo:
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if s["task"][i] != p["task"][j]:
            return False, word
        for a in range(3):
            todo.append((s["maps"][a][i], p["next"][j][a], word + [a]))
    return True, None


def evaluate(r, s, words, truth):
    p = r["model"]
    exact = False
    witness = None
    predictions = [None] * len(words)
    if p is not None:
        if r["policy"] in ("direct", "early"):
            for i, w in enumerate(words):
                z = 0
                for j in w:
                    z = p["next"][z][j]
                predictions[i] = p["task"][z]
        else:
            model = ObservationModel(r)
            predictions = model.predict_many([[ABC[i] for i in w] for w in words])
        if s["kind"] in KINDS:
            exact, witness = equivalent(s, p)
    passed = p is not None and predictions == truth
    return dict(
        answers=predictions,
        passed=passed,
        solved=passed and exact,
        witness=witness,
        admitted=r["accepted"],
        reasons=r["reasons"],
        fees=r["spent"],
        labels=r["target_calls"],
        seconds=r["seconds"],
        selected=r.get("selected"),
        states=p["dimension"] if p else None,
        order=max([x["order"] for x in r.get("rules", [])] or [0]),
    )


def diagnosis(s, r, noisy):
    results = {}
    model = ObservationModel(r)
    for mode in ("adaptive", "greedy", "snapshot"):
        # Same fitted program, observation stream, answer policy and 64-unit cap.
        def price(w, ids):
            return 1 + len(w) // 10 + sum(s["fees"][j] for j in ids)

        program = (
            r["plan"]
            if mode == "adaptive"
            else plan(r["model"], r["rules"], price, mode)
        )
        attempts = []
        start = time.perf_counter()
        for z in range(s["n"]):
            for repeat in range(3):
                visits = Counter()

                def cb(seq, ports):
                    w = tuple(ABC.index(a) for a in seq)
                    source = observe(
                        s, w, 100000 * (repeat + 1) + visits[w], 0.04 * noisy, origin=z
                    )
                    visits[w] += 1
                    return {k: source[k] for k in ports}

                if mode == "adaptive":
                    row = model.diagnose(cb, budget=64, cost=reset)
                else:
                    meter = _Access(ABC, CHANNELS, s["fees"], cb, None, 64, reset, 64)
                    meter.phase = "diagnosis"
                    row = run_plan(program, r["rules"], r["vote_margin"], meter)
                row.update(
                    start=z,
                    repeat=repeat,
                    correct=row["answer"] == s["task"][z],
                    target=s["task"][z],
                )
                attempts.append(row)
        results[mode] = dict(
            attempts=attempts, plan=program, seconds=time.perf_counter() - start
        )
    return results


def ci(values):
    rng = np.random.default_rng(414491)
    blocks = []
    for kind in KINDS:
        vals = [v for k, v in values if k == kind]
        blocks.append(rng.choice(vals, (10000, len(vals))).sum(axis=1))
    return np.quantile(np.sum(blocks, axis=0) / len(values), [0.025, 0.975]).tolist()


def summarize(items):
    out = {}
    for n in ("0", "1"):
        rows = [(v["kind"], v["runs"][n]) for v in items if v["kind"] in KINDS]
        methods = {}
        for arm in ARMS:
            values = [r["arms"][arm] for k, r in rows]
            methods[arm] = dict(
                solved=sum(x["solved"] for x in values),
                admitted=sum(x["admitted"] for x in values),
                passed=sum(x["passed"] for x in values),
                spent=sum(x["fees"] for x in values),
                labels=sum(x["labels"] for x in values),
                seconds=sum(x["seconds"] for x in values),
                by={
                    kind: sum(r["arms"][arm]["solved"] for k, r in rows if k == kind)
                    for kind in KINDS
                },
                ci=ci(
                    [
                        (
                            k,
                            int(r["arms"]["joint"]["solved"])
                            - int(r["arms"][arm]["solved"]),
                        )
                        for k, r in rows
                    ]
                ),
            )
        live = {}
        for mode in ("adaptive", "snapshot", "greedy"):
            trials = [
                x
                for k, r in rows
                if r["diagnosis"]
                for x in r["diagnosis"][mode]["attempts"]
            ]
            total = sum(r["n"] * 3 for k, r in rows)
            live[mode] = dict(
                correct=sum(x["correct"] for x in trials),
                attempted=len(trials),
                eligible=total,
                wrong=sum(not x["correct"] and x["answer"] is not None for x in trials),
                spent=sum(x["spent"] for x in trials),
                ci=ci(
                    [
                        (
                            k,
                            (
                                float(
                                    np.mean(
                                        [
                                            int(x["correct"]) - int(y["correct"])
                                            for x, y in zip(
                                                r["diagnosis"]["adaptive"]["attempts"],
                                                r["diagnosis"][mode]["attempts"],
                                            )
                                        ]
                                    )
                                )
                                if r["diagnosis"]
                                else 0
                            ),
                        )
                        for k, r in rows
                    ]
                ),
            )
        out[n] = dict(arms=methods, live=live)
    return out


def score(src, dest):
    seal = read(src / "seal.json")
    fixtures = read(src / "fixtures.json")
    required = {"fixtures.json"}
    for i, s in enumerate(fixtures):
        for n in [0, 1] if s["kind"] in KINDS else [0]:
            for arm in ARMS if s["kind"] in KINDS else ["joint"]:
                required.add(f"{i}-{n}-{arm}.json")
    if set(seal) != required or not all(
        sha(src / name) == h for name, h in seal.items()
    ):
        raise ValueError("Incomplete or altered study")
    items = []
    for i, s in enumerate(fixtures):
        rng = random.Random(4104849 + i)
        words = [rng.choices(range(3), k=n) for n in (36, 64) for _ in range(128)]
        held = set(map(tuple, words))
        if len(held) != 256:
            raise ValueError("Duplicate")
        truth = [label(s, w) for w in words]
        runs = {}
        for n in [0, 1] if s["kind"] in KINDS else [0]:
            row = dict(n=s["n"], arms={}, diagnosis={})
            for arm in ARMS if s["kind"] in KINDS else ["joint"]:
                r = read(src / f"{i}-{n}-{arm}.json")
                if any(tuple(a["steps"]) in held for a in r["observations"]):
                    raise ValueError("Evaluation overlap")
                row["arms"][arm] = evaluate(r, s, words, truth)
                if arm == "joint" and r["accepted"] and s["kind"] in KINDS:
                    row["diagnosis"] = diagnosis(s, r, n)
            runs[str(n)] = row
        items.append(dict(kind=s["kind"], words=words, truth=truth, runs=runs))
    summary = summarize(items)
    write(dest, dict(systems=items, summary=summary))
    for noise, v in summary.items():
        print("noise", noise)
        for arm, m in v["arms"].items():
            print(
                arm,
                m["solved"],
                m["admitted"],
                m["passed"],
                m["spent"],
                m["labels"],
                round(m["seconds"], 2),
                list(m["by"].values()),
                np.round(m["ci"], 4),
            )
        for mode, m in v["live"].items():
            print(mode, m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    score(args.folder, args.out)
