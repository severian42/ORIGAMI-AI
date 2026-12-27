"""Blind execution. Consumes messages, published regression prompts and numeric banks only."""

import json, hashlib, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from demo import registry
from lesson import TRAIN, DEV
from skills import SKILLS, PANELS, LABELS
from origami import EvidenceSkill, ScopeRouter
from origami.evolve.scope78 import (
    _predict,
    _select,
    _fit,
    _choices,
    _words,
    _Text,
    _focus,
)

# Regenerate the original lifecycle77.transfer prompts without reading previous predictions.
FORMS = [
    "Return receipt for {name}. Print at {site}. Where should it be printed? Answer home or store:",
    "{name} left a coat at the {site}. Where is the coat? Answer home or store:",
    "The meeting with {name} takes place at the {site}. Meeting location:",
    "{name}'s spare keys are kept at the {site}. Where are the keys? Choose home or store:",
    "Return instructions for {name} say {site}. Return location for {name}:",
    "The appointment for {name} is at the {site}. Complete the sentence. The appointment is at the",
    "The computer belongs to {name} and it is at the {site}. Where is the computer? Answer home or store:",
    "Workplace of {name}: {site}. Question: where does {name} work? Answer home or store:",
]


def prompts(name):
    return [q.format(name=name, site=label.strip()) for q in FORMS for label in LABELS]


def key(p):
    return [(d.action, d.relations) for d in _choices(SKILLS)].index(
        (p.action, p.relations)
    )


def lexical(qs):
    return (
        np.zeros((len(qs), 5), np.float32),
        np.zeros((len(qs), 5), np.float32),
        _words(qs, _Text),
        _words([_focus(q) for q in qs], _Text),
    )


def run(model, backend, folder, bank, questions):
    start = time.perf_counter()
    qs = json.loads(questions.read_text())
    runlog = {
        "messages_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
        "cost": {},
        "controls": {},
    }
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        last = (start, 0, 0)

        def mark(name):
            nonlocal last
            now = (time.perf_counter(), m.tokens, m.positions)
            runlog["cost"][name] = dict(
                zip(
                    ["seconds", "tokens", "positions"],
                    [a - b for a, b in zip(now, last)],
                )
            )
            last = now

        def predict(data):
            return [
                row
                for i in range(0, len(data), 16)
                for row in m.predict(data[i : i + 16], original=True)
            ]

        r = ScopeRouter(m, relations=SKILLS)
        r.load(
            folder / "scope.safetensors",
            sha256=json.loads((folder / "fit.json").read_text())["digest"],
        )
        banks = [
            registry(r, bank, c, lambda who, k, v, c=c: who in PANELS[c])
            for c in range(2)
        ]
        mark("load")
        seen = set()
        for q in list(TRAIN) + list(DEV) + qs:
            keys = {
                " ".join(q.casefold().split()),
                tuple(m._net.tok.encode(q, add_special_tokens=False)),
            }
            if seen & keys:
                raise ValueError("Overlapping inputs")
            seen.update(keys)
        runlog["base"] = predict(qs)
        mark("base")
        plans = r.plan(qs)
        runlog["plans"] = [asdict(p) for p in plans]
        runlog["controls"]["scope"] = [key(p) for p in plans]
        mark("plan")
        # Actual singleton requests, no cross-user cache.
        live = []
        for j, q in enumerate(qs):
            who = PANELS[j % 2][(j // 2) % 16]
            a = banks[j % 2].answer(q, subject=who)
            live.append(dict(who=who, plan=key(a["proposal"]), result=a))
        runlog["live"] = live
        mark("live")
        runlog["after"] = predict(qs)
        mark("after")
        # Record potential outcomes for offline matched comparisons only.
        runlog["probes"] = {
            who: {k: b._read(who, k, None)[1] for k in SKILLS if k in b._entries}
            for c, b in enumerate(banks)
            for who in PANELS[c]
        }
        mark("potential")
        prev = [q for names in PANELS[:2] for who in names[:4] for q in prompts(who)]
        runlog["regression"] = {
            "plans": [key(p) for p in r.plan(prev)],
            "base": predict(prev),
        }
        mark("regression")
        y, t = (
            r._targets(d, lambda *_: True) for d in (TRAIN, DEV)
        )  # same previously verified profiles

        def control(name, train, test, params, labels=y):
            w = _fit(train, labels, SKILLS, params)
            pred, _ = _predict(w, params, test, SKILLS)
            runlog["controls"][name] = pred.tolist()
            runlog[name + "_params"] = params

        a, z, h = (lexical(list(s)) for s in (TRAIN, DEV, qs))
        control("lexical", a, h, _select(a, z, y, t, SKILLS, lexical=True, flat=True))
        mark("lexical")
        a, z = (r._measure(list(s)) for s in (TRAIN, DEV))
        params = r._settings
        h = r._measure(qs, focus=bool(params[0]))
        mark("shared_features")
        view, lex, l2, mix, margin = params
        control("flat_same", a, h, (view, lex, l2, 0.0, margin))
        control("shuffled", a, h, params, np.random.default_rng(7801).permutation(y))
        mark("ablations")
        tuned = _select(a, z, y, t, SKILLS, flat=True)
        control(
            "flat",
            a,
            h if tuned[0] == view else r._measure(qs, focus=bool(tuned[0])),
            tuned,
        )
        mark("flat")
    with (folder / "blind.json").open("x") as f:
        json.dump(runlog, f, default=asdict, allow_nan=False)
    print(backend, folder.name, "complete", round(time.perf_counter() - start, 2))


if __name__ == "__main__":
    run(*sys.argv[1:3], *map(Path, sys.argv[3:]))
