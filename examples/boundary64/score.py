"""Replay the frozen fit before examining any external decisions."""

from pathlib import Path
from time import perf_counter as clock
import sys, json
import numpy as np
from origami import BoundaryDiscovery
from origami.evolve.job import _key
from run import ARMS, BUDGET, Text, fit_stream, store


def load(path):
    obj = json.loads(Path(path).read_text())
    if _key(obj["report"]) != obj["sha256"]:
        raise ValueError("Changed fit")
    return obj["report"]


def audit(r, cpu, proposals, history, held, arms=ARMS):
    def render(key, j):
        return [row["text"][j] for row in held["tests"][key]]

    prompts = sum(
        [render("standard", 0)]
        + [render(k, 3) for k in ("standard", "reordered", "synonyms")],
        [],
    )
    start = clock()
    view = r._r._view(prompts)
    shared = clock() - start
    outputs = {}
    # One forward per request. Reuse exactly the same features for all versions.
    for a in arms:
        start = clock()
        obj, v = (cpu, Text(prompts)) if a == "text" else (r, view)
        base = obj._base_labels(v)
        preds = [base]
        edits = []
        for c in history[a]:
            edits.append(c.apply(prompts, v))
            preds.append(preds[-1] ^ edits[-1])
        elapsed = clock() - start
        trials = [c.apply(prompts, v) for c in proposals[a]]
        outputs[a] = dict(
            predictions=np.asarray(preds).astype(int).tolist(),
            trials=np.asarray(trials).astype(int).tolist(),
            seconds=elapsed,
        )
    truth = []
    for variant in ("standard", "standard", "reordered", "synonyms"):
        for row in held["tests"][variant]:
            a = [row["base"]]
            for flip in row["flips"]:
                a.append(a[-1] ^ flip)
            truth.append(a)
    return dict(
        labels=np.array(truth).T.tolist(),
        events=held["events"],
        family=held["family"],
        directional=held["directional"],
        shared=shared,
        outputs=outputs,
    )


def main(data, root, qwen, smol):
    data, root = Path(data), Path(root)
    train = json.loads((data / "learn.json").read_text())
    fits = {m: load(root / (m + ".json")) for m in ("qwen", "smol")}
    for f in fits.values():
        if (
            f["data"] != _key(train)
            or f["budget"] != BUDGET
            or len(f["streams"]) != len(train)
        ):
            raise ValueError("Training mismatch")
    held = json.loads((data / "external.json").read_text())
    for name, model in zip(fits, (qwen, smol)):
        f = fits[name]
        rows = []
        with BoundaryDiscovery(model, backend="mlx") as r:
            if _key(r._binding) != _key(f["config"]):
                raise ValueError("Wrong model")
            for i, (tr, s, h) in enumerate(zip(train, f["streams"], held, strict=True)):
                start = r._r._net.work["fit_positions"]
                rec, cost, cpu, history, proposals = fit_stream(r, tr)
                if _key(rec) != _key(s["records"]):
                    raise ValueError(("Replay disagreement", name, i))
                middle = r._r._net.work["fit_positions"]
                rows.append(audit(r, cpu, proposals, history, h))
                rows[-1].update(
                    fit_positions=middle - start,
                    audit_positions=r._r._net.work["fit_positions"] - middle,
                )
                print(name, i, "replayed", flush=True)
        store(
            root / (name + "-audit.json"), dict(fit=_key(f), held=_key(held), rows=rows)
        )


def directional(data, root, qwen, smol):
    """Separate follow-up. Seal each model before opening its answers."""
    from collections import Counter
    from recount import count, summarize

    arms = ("adaptive", "short", "same_queries", "tree", "text", "preserve")
    root, data = Path(root), Path(data)
    train = json.loads((data / "learn.json").read_text())
    if len(train) != 6:
        raise ValueError("Supply the six directional streams")
    for name, checkpoint in (("qwen", qwen), ("smol", smol)):
        locked = []
        readers = []
        with BoundaryDiscovery(checkpoint, backend="mlx", feature_order="mixed") as r:
            for i, tr in enumerate(train):
                start = r._r._net.work["fit_positions"]
                records, cost, cpu, history, proposals = fit_stream(r, tr, arms)
                locked.append(
                    dict(
                        records=records,
                        cost=cost,
                        positions=r._r._net.work["fit_positions"] - start,
                    )
                )
                readers.append((r._base, cpu, history, proposals))
                print(name, "locked stream", i, flush=True)
            study = dict(
                config=r._binding, streams=locked, data=_key(train), budget=BUDGET
            )
            store(root / (name + "-directional.json"), study)
            held = json.loads((data / "external.json").read_text())
            rows = []
            for h, (base, cpu, history, proposals) in zip(held, readers, strict=True):
                r._base = base
                rows.append(audit(r, cpu, proposals, history, h, arms))
            store(
                root / (name + "-directional-audit.json"),
                dict(rows=rows, held=_key(held), fit=_key(study)),
            )
            counts = {}
            for a in arms:
                seq = [count(a, s, h) for s, h in zip(locked, rows, strict=True)]
                counts[a] = summarize(sum(seq, Counter()))
            store(root / (name + "-counts.json"), counts)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--directional"]:
        directional(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
