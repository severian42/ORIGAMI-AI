"""Matched counterfactuals. This process never opens the external answers."""

import argparse, json, random, time
from pathlib import Path
from time import perf_counter as clock
from origami.evolve.job import DEFAULTS, _open, _key, _commit
from origami.evolve.episodes import fit, encode, delta, predict, assess, value
from origami.evolve.inheritance import ACTIONS, forecast, decide, verify
from origami.evolve.artifacts import digest

TRACKS = (*ACTIONS, "sft", "sft_replay", "sft_extra")


def settings(seed):
    return dict(
        DEFAULTS,
        seed=seed,
        review_budget=0,
        rounds=4,
        steps=10,
        batch=8,
        context=512,
        rank=8,
        depth=4,
        tokens=5,
        lr=0.001,
        inheritance="predictive",
    )


def train(net, base, parent, s, replay, action, cfg, check):
    start = clock()
    net._plain_sft = action in ("sft", "sft_replay", "sft_extra")
    carry, old = ACTIONS.get(action, (False, False))
    net.fold.restore(parent if carry else base)
    teacher = replay if old else s["teach"][:2]
    rows = dict(s, teach=s["teach"] + replay) if action == "sft_replay" else s
    if action == "sft_extra":
        rows = dict(s, teach=s["teach"] + s["practice"])
    states = []
    overhead = clock() - start

    def observe(i, best, dev, elapsed, work):
        states.append(
            (best, dict(round=i, dev=dev, seconds=elapsed + overhead, work=work))
        )

    try:
        arm = fit(
            net,
            rows,
            "supervised" if net._plain_sft else "recursive",
            cfg,
            teacher,
            None,
            check,
            observe=observe,
        )
    finally:
        net._plain_sft = False
    return arm, states


def practice_control(seed):
    def lesson(mark):
        def part(lo, n):
            return [
                dict(
                    prompt=f"{mark} {i}. {v} the ticket.\nCode:", answer=y, group=str(i)
                )
                for i in range(lo, lo + n)
                for v, y in (("Open", "A"), ("Close", "B"))
            ]

        return dict(
            name=mark,
            verifier="exact",
            teach=part(10, 10),
            practice=part(20, 4),
            dev=part(24, 8),
        )

    return lesson("Source"), lesson("Target")


def run(model, out, seed, data, control=False, backend="mlx"):
    cfg = settings(seed)
    start = clock()

    def check():
        if clock() - start > 2700:
            raise TimeoutError("Training deadline")

    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    if control:
        source, target = practice_control(seed)
        tasks = {"Source": source, "Target": dict(target, parent="Source")}
    else:
        tasks = json.loads((data / f"lessons-{seed}.json").read_text())
    with _open(model, backend, cfg) as net:
        base = net.fold.snapshot()
        baseline = net.fold.identifier()
        for s in tasks.values():
            for part in ("teach", "practice", "dev"):
                encode(net, s[part])
        _commit(
            out / "setup.json",
            dict(
                model=net.profile,
                backend=net.backend,
                cfg=cfg,
                inputs=_key(tasks),
                seconds=clock() - start,
                base=baseline,
            ),
        )
        sources = {}
        for name, s in tasks.items():
            if not s.get("parent"):
                arm, states = train(net, base, base, s, None, "sft", cfg, check)
                sources[name] = net.fold.snapshot()
                _commit(
                    out / (name + ".json"), dict(source=arm, id=net.fold.identifier())
                )
                continue
            p = sources[s["parent"]]
            replay = tasks[s["parent"]]["teach"][:2]
            before = dict(net.work)
            net.fold.restore(base)
            pilot = forecast(net, base, p, s["teach"], replay, cfg, check)
            assert net.fold.identifier() == baseline
            assert verify(pilot, len(s["teach"]), cfg) == pilot["action"]
            plan = dict(
                name=name,
                parent=s["parent"],
                pilot=pilot,
                ce=decide(pilot["readings"], "pilot_ce", cfg["max_norm"])["action"],
            )
            _commit(out / (name + "-lock.json"), plan)
            rng = random.Random(seed + sum(map(ord, name)))
            order = list(TRACKS)
            rng.shuffle(order)
            arms = {}
            saved = set()
            for k in order:
                arm, states = train(net, base, p, s, replay, k, cfg, check)
                checkpoints = []
                for snapshot, desc in states:
                    tag = digest(snapshot, net.fold.meta)
                    if tag not in saved:
                        net.fold.restore(snapshot)
                        path = out / (tag + ".safetensors")
                        if not path.exists():
                            net.fold.export(path, audit_digest=tag)
                        if net.fold.load(path, audit_digest=tag) != tag:
                            raise ValueError("Round trip")
                        saved.add(tag)
                    checkpoints.append(dict(desc, tag=tag))
                assert len(checkpoints) == cfg["rounds"]
                arms[k] = dict(arm, checkpoints=checkpoints)
            record = dict(
                plan=_key(plan), order=order, arms=arms, work=delta(net, before)
            )
            _commit(out / (name + ".json"), record)
            print(
                name,
                "elapsed",
                round(clock() - start, 1),
                "updates",
                net.work["updates"],
                flush=True,
            )
            if control:
                print(
                    json.dumps(
                        dict(
                            choice=pilot["action"],
                            loss=pilot["scores"],
                            seconds=pilot["seconds"],
                            parent_norm=next(iter(sources.values())) is not None,
                            dev={
                                k: [
                                    (round(v["seconds"], 2), value(v["dev"]))
                                    for v in a["checkpoints"]
                                ]
                                for k, a in arms.items()
                            },
                        )
                    )
                )
        _commit(out / "done.json", dict(work=net.work, seconds=clock() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--seed", type=int, default=113)
    p.add_argument("--control", action="store_true")
    a = p.parse_args()
    run(a.model, a.out, a.seed, a.data, a.control)
