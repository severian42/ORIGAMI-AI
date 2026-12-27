"""Exploratory selective rollback. Freeze interventions before reading new response pairs."""

from origami.evolve.nexus_mlx import Bank, Native, ridge
from origami.evolve.nexus import _read, _atomic, flags, digest, read_projection
from pathlib import Path
import numpy as np
import argparse, random


def reserve():
    # Six unseen wordings of each request, balanced across the original eight client identities.
    forms = [
        ("Please {a} a pickup for client {x} today.", "reserve", "cancel"),
        ("Client {x} wants to {a} the pickup.", "schedule", "cancel"),
        ("Pickup log for {x}: {a} this ride.", "book", "cancel"),
        ("Request from {x}: pickup {a}.", "required", "no longer required"),
        ("For {x}, {a} the pickup request.", "create", "withdraw"),
        ("Can we {a} a pickup under {x}?", "arrange", "call off"),
    ]
    transfers = [
        "Switch the pickup from {x} to {y}.",
        "Move {x}'s ride to {y}.",
        "Pickup was booked for {x}. Give it to {y} instead.",
        "Please cancel the booking for {x}, then book {y}.",
        "Swap pickup owner. Old: {x}. New: {y}.",
        "The client taking over {x}'s pickup is {y}.",
    ]
    out = {"dispatch": [], "handoff": []}
    rng = random.Random(485)
    for k, (q, p, m) in enumerate(forms):
        for i, x in enumerate("ABCDEFGH"):

            def emit(label, a, b):
                num = rng.randint(11000, 99999)
                for text, ans in (a, b):
                    out[label].append(
                        dict(prompt=f"Case {num}. {text}\nReply:", answer=ans)
                    )

            emit(
                "dispatch",
                (q.format(a=p, x=x), "book " + x),
                (q.format(a=m, x=x), "drop " + x),
            )
            y = "ABCDEFGH"[(i + 1 + k % 3) % 8]

            def move(l, r):
                return transfers[k].format(x=l, y=r), f"drop {l};book {r}"

            emit("handoff", move(x, y), move(y, x))
    out["retention"] = []
    for i in range(16):
        out["retention"].append(
            dict(
                prompt=f"ID: 348\nCopy: 348\nID: {172+15*i}\nCopy:",
                answer=str(172 + 15 * i),
            )
        )
    for i in range(16):
        a, b = 31 + i, i % 7 + 2
        out["retention"].append(
            dict(prompt=f"7 + 2 = 9\n{a} + {b} =", answer=str(a + b))
        )
    return out


def restore(n, prior, new, old, other):
    """Cancel only a pair's common shift on its historical readout direction."""
    mx = n.mx
    q = Bank(n, old)
    anchors = Bank(n, other)
    labels = np.array([q.labels[s[0]] for s in q.spans])
    t = np.unique(labels)
    if len(t) != 2 or np.any(labels[::2] == labels[1::2]):
        raise ValueError("Expected two opposing first tokens")
    v = n.V[mx.array(t)].astype(mx.float32)
    axis = (v[0] - v[1]) * n.m.norm.weight.astype(mx.float32)
    axis = axis / mx.linalg.norm(axis)
    pos = mx.array([s[0] for s in q.spans])
    X = q.unit[pos]
    skip = q.skip[pos].astype(mx.float32) / q.scale[pos]
    h = skip + X @ new.astype(mx.float32).T
    previous = skip + X @ prior.astype(mx.float32).T

    def avg(x):
        return mx.repeat(x.reshape(-1, 2).mean(axis=1), 2)

    past = avg((previous - h) @ axis)
    # Identical design matrix, same constraints, same rank. Only the target changes.
    tasks = {
        "inherit_mean": past,
        "zero_mean": -avg(h @ axis),
        "reverse": -past,
        "inherit_full": (previous - h) @ axis,
    }
    basis = mx.concatenate([X, anchors.unit])
    states = {}
    for mode, values in tasks.items():
        rhs = mx.concatenate([values, mx.zeros((len(anchors.labels),))])
        factor = ridge(basis, rhs[:, None], 0.018)
        states[mode] = (new.astype(mx.float32) + axis[:, None] * factor).astype(
            new.dtype
        )
        mx.eval(states[mode])
    return states


def run(model, root):
    n = Native(model)
    path = root / "0-nexus"
    j = _read(path / "journal.json")
    if (
        digest(j) != _read(root / "locked.json")["decisions"]["0-nexus"]
        or j["profile"] != n.profile
    ):
        raise ValueError("Unexpected run")
    w = [
        read_projection(
            n, path / f"stage-{s:02d}.safetensors", j["history"][s - 1]["sha256"]
        )
        for s in (5, 6)
    ]
    old = j["lessons"][0]["teach"]
    other = [r for l in j["lessons"][1:] for r in l["teach"]]
    states = {"stage5": w[0], "stage6": w[1], **restore(n, *w, old, other)}
    panels = reserve()
    rows = sum(panels.values(), [])
    outputs = {}
    for key, current in states.items():
        n.set(current)
        pred = n.greedy([r["prompt"] for r in rows])
        scores = {}
        offset = 0
        for name, part in panels.items():
            ans = pred[offset : offset + len(part)]
            scores[name] = {
                **flags([x == r["answer"] for x, r in zip(ans, part, strict=True)]),
                "outputs": ans,
            }
            offset += len(part)
        norm = (
            n.mx.linalg.norm(
                (current.astype(n.mx.float32) - w[1].astype(n.mx.float32))
            ).item()
            / n.norm
        )
        outputs[key] = {"results": scores, "fraction": norm}
        print(
            key, norm, [(r["correct"], r["both"]) for r in scores.values()], flush=True
        )
    _atomic(
        root / "recovery.json", dict(study=digest(j), inputs=panels, results=outputs)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.model, a.out)
