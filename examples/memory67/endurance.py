"""Maximum-length diagnostic with a domain change and weights-only reload."""

from pathlib import Path
import sys, json
from time import perf_counter
from origami import InvariantMemory

panels, runs, out = map(Path, sys.argv[1:4])
if len(sys.argv) != 6 or not __debug__:
    raise ValueError(
        "Supply panel, study, output, Qwen and SmolLM paths in normal assertion mode"
    )


def read(p):
    return json.loads(p.read_text())


train = []
test = []
for name, n in (("rules1", 4), ("bank1", 2), ("clinc1", 2)):
    train += read(panels / (name + ".json"))[:n]
    test += read(panels / (name + "-audit.json"))[:n]
book = {
    s: y
    for lesson in train
    for p in lesson["pairs"] + lesson["checks"]
    for s, y in zip(p, "AB")
}
truth = {s: y for g in test for p in g for s, y in zip(p, "AB")}
assert len(book) == 256 and len(truth) == 320 and not set(book) & set(truth)


def verify(s, y):
    return book[s] == y


def judge(s, y):
    return truth[s] == y


out.mkdir(mode=0o700, exist_ok=False)
for name, path in zip(("qwen", "smol"), sys.argv[4:]):
    summaries = {}
    rates = read(runs / name / "dev.json")["rates"]
    positions = []
    for mode in ("invariant", "distill", "sequential"):
        settings = dict(
            backend="mlx",
            steps=24,
            seed=6780,
            mode=mode,
            lr=rates["uniform" if mode == "sequential" else mode],
            gate=mode != "sequential",
            strength=0.1 if mode == "distill" else 0.25,
        )
        a = out / (name + "-" + mode)
        with InvariantMemory(path, **settings) as learner:
            t = perf_counter()
            reports = [
                learner.teach(
                    g["pairs"], checks=g["checks"], edges=g["edges"], verify=verify
                )
                for g in train
            ]
            elapsed = perf_counter() - t
            positions.append(sum(r["updates_positions"] for r in reports))
            audit = learner.audit(test, verify=judge)
            external = learner.predict(list(truth), trace=True)
            assert external["margins"] == audit["margins"][-1]
            learned = sum(r["action"] == "learn" for r in reports)
            learner.save(a.with_suffix(".history"))
            if learned:
                learner.save_receiver(a.with_suffix(".safetensors"))
            assert (
                learner.rollback() == 7
                and learner.predict(list(truth), trace=True)["margins"]
                == audit["margins"][7]
            )
        if learned:
            with InvariantMemory(path, backend="mlx") as empty:
                stamp = empty.load_receiver(a.with_suffix(".safetensors"))
                assert (
                    empty.version == 0
                    and not empty._states
                    and not empty._events
                    and empty.predict(list(truth), trace=True) == external
                )
        if mode == "invariant":
            with InvariantMemory(path, **settings) as replay:
                assert replay.restore(a.with_suffix(".history"), verify=verify) == 8
                assert replay.predict(list(truth), trace=True) == external
        records = audit["lessons"]
        summary = dict(
            accepted=learned,
            total_after=audit["correct"][-1],
            original=audit["correct"][0],
            old_after=sum(x["final"] for x in records[:4]),
            old_initial=sum(x["immediate"] for x in records[:4]),
            old_at_four=sum(
                x * y > 0 for x, y in zip(audit["margins"][4][:160], [1, -1] * 80)
            ),
            dropped=sum(len(x["lost_later"]) for x in records[:7]),
            old_eligible=sum(x["immediate"] for x in records[:7]),
            positions=positions[-1],
            trajectory=audit["correct"],
            final_pairs=sum(x["final_pairs"] for x in records),
            seconds=elapsed,
        )
        print(name, mode, summary, flush=True)
        summaries[mode] = summary
        a.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    report=reports,
                    audit=audit,
                    settings=settings,
                    summary=summary,
                    receiver=stamp if learned else None,
                )
            )
        )
    assert len(set(positions)) == 1
    (out / (name + "-summary.json")).write_text(json.dumps(summaries))
