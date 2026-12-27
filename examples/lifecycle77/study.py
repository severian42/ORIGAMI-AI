"""Freeze decisions from ungraded text before the event replay."""

import sys, time, json
from pathlib import Path
import numpy as np
from lesson import TRAIN, DEV, TERMS, LABELS, SCOPE
from origami import LifecycleReceiver, TemporalReceiver, EvidenceSkill
from origami.evolve import lifecycle77 as lib
from origami.evolve.temporal76 import _profiles

NAMES = lib._vocabulary(LABELS)
FLIP = np.array([i ^ 1 if i < 8 else i for i in range(14)])


def read(f):
    return json.loads(Path(f).read_text())


def baseline(x, z, h, y, t, lexical):
    stats = lib._normalize(x[0])
    best = None
    for strength in (1.0, 2.0) if lexical else (0.0, 2.0):

        def features(v):
            a, words, roles = v
            if lexical:
                e = np.column_stack([strength * words, np.ones(len(words), np.float32)])
                o = 2 * roles
            else:
                e, o = lib._inputs(a, stats, words, roles, strength)
            return np.vstack([np.column_stack([e, o]), np.column_stack([e, -o])])

        a, d, q = [features(v) for v in (x, z, h)]
        for l2 in (0.1, 1.0, 3.0):
            w = lib._ridge(a, np.eye(14)[np.r_[y, FLIP[y]]], l2)

            def choose(b, gap):
                s = b[: len(b) // 2] @ w
                r = np.sort(s, axis=1)
                return np.where(r[:, -1] - r[:, -2] <= gap, 9, s.argmax(1))

            for gap in (0.0, 0.06, 0.12):
                key = lib._cost(t, choose(d, gap))
                if not best or key > best[0]:
                    best = (key, choose(q, gap).tolist(), (strength, l2, gap))
    return best[1:]


def run(model, backend, out, messages, previous):
    qs = read(messages)
    arms = {}
    config = {}
    cost = {}
    state = [time.perf_counter(), 0, 0]
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:

        def mark(key):
            now = [time.perf_counter(), m.tokens, m.positions]
            cost[key] = [a - b for a, b in zip(now, state)]
            state[:] = now

        r = LifecycleReceiver(m, scope=SCOPE, terms=TERMS)
        info = read(out / "fit.json")
        r.load(out / "head.safetensors", sha256=info["digest"])
        mark("load")
        arms["learned"] = [NAMES.index(a) for a in r.plan(qs)]
        mark("learned")
        if previous:
            prev = TemporalReceiver(m, scope=SCOPE, terms=TERMS)
            prev.load(
                previous / "receiver.safetensors",
                sha256=read(previous / "gate.json")["digest"],
            )
            arms["prior"] = [
                list(_profiles(LABELS)).index(v["profile"]) for v in prev.plan(qs)
            ]
            mark("prior")
        seen = set()
        x, z = [r._encoder._measure(list(v), seen) for v in (TRAIN, DEV)]
        # Endpoint reflections within test are intentional. Check each against the fit data.
        for q in qs:
            if (
                " ".join(q.casefold().split()) in seen
                or tuple(m._net.tok.encode(q, add_special_tokens=False)) in seen
            ):
                raise ValueError("Train/test overlap")
        h = r._encoder._measure(qs)
        y, t = [np.array([NAMES.index(a) for a in v.values()]) for v in (TRAIN, DEV)]
        mark("feature_replay")
        for name, lex in (("flat", False), ("lexical", True)):
            arms[name], config[name] = baseline(x, z, h, y, t, lex)
            mark(name)
        gate = info["gate"]
        for name, labels in [
            ("replay", y),
            ("shuffle", np.random.default_rng(7701).permutation(y)),
        ]:
            w = lib._fit_readout(*x, labels, gate["ridge"], gate["lexical"], r._book)
            scores = lib._signals(w, *h, r._book)
            arms[name] = lib._choose(scores, gate["mix"], gate["margin"]).tolist()
            if name == "replay":
                arms["no_effect_term"] = lib._choose(
                    scores, 0.0, gate["margin"]
                ).tolist()
            mark(name)
        if arms["replay"] != arms["learned"]:
            raise RuntimeError("Cold readout mismatch")
    with (out / "predictions.json").open("x") as f:
        json.dump(dict(messages=qs, arms=arms, cost=cost, config=config), f)


if __name__ == "__main__":
    _, model, backend, output, messages, *old = sys.argv
    run(model, backend, Path(output), messages, Path(old[0]) if old else None)
