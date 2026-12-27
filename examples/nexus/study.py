"""Lock all trajectories on development data before examining any test performance."""

import time, argparse
from pathlib import Path
from lessons import curriculum, protect, NAMES
from origami.evolve.nexus import (
    Panels,
    Pathway,
    flags,
    digest,
    _atomic,
    validate,
    save_stage,
    write_projection,
)
from origami.evolve.nexus_mlx import Native, Bank

ARMS = (
    "nexus",
    "adaptive",
    "ablated",
    "shuffled",
    "unpaired",
    "fixed",
    "inherit",
    "current",
    "sequential",
    "replay",
    "projected",
    "joint",
    "reset",
)
ORDERS = (NAMES, tuple(reversed(NAMES)))
SEEDS = (73, 42)


def readouts(bank, w):
    hits, conf = bank.evaluate(w, range(len(bank.rows)))
    answers = []
    for i in range(0, len(hits), 32):
        block = flags(hits[i : i + 32])
        block["margin"] = conf[i : i + 32].tolist()
        answers.append(block)
    return dict(zip(NAMES, answers, strict=True))


def safety(control, w):
    bits, out = control.evaluate(w, range(len(control.rows)))
    return dict(flags=bits.tolist(), top=out.tolist(), correct=int(bits.sum()))


def train(model, data, out):
    start = time.monotonic()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    n = Native(model)
    mx = n.mx
    mx.set_cache_limit(768 * 1024**2)
    sessions = {}
    lock = {}
    lessons = curriculum(data)
    anchors = protect(data)
    p = Panels(n, lessons, anchors)
    print("training", n.profile, n.initial.shape, n.work, flush=True)
    for i, (order, seed) in enumerate(zip(ORDERS, SEEDS, strict=True)):
        # Reverse the method execution order to limit temperature effects.
        for arm in ARMS if i == 0 else ARMS[::-1]:
            key = f"{i}-{arm}"
            folder = out / key
            folder.mkdir(mode=0o700)
            c = Pathway(p, arm, seed, deadline=start + 1800)
            record = dict(
                schema="origami.nexus/1",
                profile=n.profile,
                seed=seed,
                mode=arm,
                lessons=[next(s for s in lessons if s["name"] == k) for k in order],
                protect=anchors,
                history=[],
                tolerance=0,
            )
            for k in order:
                event = c.step(k)
                if arm == "nexus":
                    save_stage(n, c, folder)
                record["history"].append(event)
                _atomic(folder / "journal.json", record)
            if arm != "nexus":
                record["final_hash"] = write_projection(
                    n, c.w, folder / "final.safetensors"
                )
                _atomic(folder / "journal.json", record)
            lock[key] = digest(record)
            sessions[key] = c
            print(
                key,
                [(e["name"], e["selection"]) for e in c.history],
                round(sum(e["seconds"] for e in c.history), 2),
                flush=True,
            )
    _atomic(
        out / "locked.json",
        dict(decisions=lock, seconds=time.monotonic() - start, work=dict(n.work)),
    )
    print("DECISIONS LOCKED", time.monotonic() - start, flush=True)
    final = curriculum(data, test=True)
    fs = validate(final, "test")
    if fs.intersection(validate(lessons)):
        raise ValueError("Shared prompts")
    auditrows = [r for s in final for r in s["test"]]
    safetyrows = protect(data, test=True)
    if {r["prompt"] for r in anchors} & {r["prompt"] for r in safetyrows}:
        raise ValueError("Shared controls")
    audit = Bank(n, auditrows)
    checks = Bank(n, safetyrows)
    origin = dict(test=readouts(audit, n.initial), control=safety(checks, n.initial))
    _atomic(
        out / "audit.json",
        dict(origin=origin, names=NAMES, heldout=final, control=safetyrows),
    )
    for key, c in sessions.items():
        record = []
        for w in c.states:
            record.append(dict(test=readouts(audit, w), control=safety(checks, w)))
        _atomic(out / key / "curve.json", dict(binding=lock[key], curve=record))
        print(
            key,
            "last",
            sum(r["correct"] for r in record[-1]["test"].values()),
            record[-1]["control"]["correct"],
            flush=True,
        )
    _atomic(
        out / "complete.json",
        dict(
            seconds=time.monotonic() - start,
            work=dict(n.work),
            peak=mx.get_peak_memory(),
        ),
    )
    print("complete", time.monotonic() - start, mx.get_peak_memory(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    train(a.model, a.data, a.out)
