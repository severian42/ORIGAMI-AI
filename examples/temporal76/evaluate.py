"""No challenge labels are read until the separate score command."""

from pathlib import Path
import json, sys, time
import numpy as np
from lesson import TRAIN, DEV, TERMS, SCOPE, LABELS
from origami import TemporalReceiver, ApplicabilityRouter, EvidenceSkill
from origami.evolve import temporal76 as core

FLIP = np.array([1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10])
PROFILES = list(core._profiles(LABELS))


def load(path):
    return json.loads(Path(path).read_text())


def flat(teach, dev, test, y, t, lex):
    stats = core._normalize(teach[0])
    best = None
    for strength in (1.0, 2.0) if lex else (0.0, 2.0):

        def feats(triple):
            f, words, roles = triple
            if lex:
                e, o = strength * words, 2 * roles
            else:
                e, o = core._inputs(f, stats, words, roles, strength)
            e = np.column_stack([e, np.ones(len(e), np.float32)]) if lex else e
            return np.vstack([np.column_stack((e, o)), np.column_stack((e, -o))])

        a, b, h = map(feats, (teach, dev, test))
        for ridge in (0.1, 1.0, 3.0):
            w = core._ridge(a, np.eye(11)[np.r_[y, FLIP[y]]], ridge)
            raw = b[: len(t)] @ w

            def decide(s, gap):
                mar = np.sort(s, axis=1)
                return np.where(mar[:, -1] - mar[:, -2] <= gap, 9, s.argmax(1))

            for gap in (0.0, 0.08, 0.16):
                hits, bad, other = core._loss(decide(raw, gap), t)
                key = (hits - 4 * bad - other, hits, -bad)
                if best is None or key > best[0]:
                    best = (
                        key,
                        decide(h[: len(h) // 2] @ w, gap),
                        [strength, ridge, gap],
                    )
    return best[1].tolist(), best[2]


def predict(model, backend, out, inputs, previous=None):
    qs = load(inputs)
    timings = {}
    arms = {}
    config = {}

    def mark(k):
        nonlocal t0, n, pad
        now = time.perf_counter()
        timings[k] = dict(
            seconds=now - t0, tokens=m.tokens - n, positions=m.positions - pad
        )
        t0, n, pad = now, m.tokens, m.positions

    t0, n, pad = time.perf_counter(), 0, 0
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        r = TemporalReceiver(m, scope=SCOPE, terms=TERMS)
        r.load(out / "receiver.safetensors", sha256=load(out / "gate.json")["digest"])
        mark("load")
        report = r.plan(qs)
        arms["temporal"] = [PROFILES.index(row["profile"]) for row in report]
        mark("temporal")
        if previous:
            v = ApplicabilityRouter(m, scope=SCOPE, terms=TERMS)
            v.load(
                previous / "router.safetensors",
                sha256=load(previous / "gate.json")["digest"],
            )
            old = v.plan(qs)
            for k, off in (("prior_once", 0), ("prior_permanent", 4)):
                arms[k] = [
                    (
                        off + LABELS.index(a["target"])
                        if a["target"]
                        else {
                            "apply": 8,
                            "investigate": 9,
                            "reverse": 9,
                            "preserve": 10,
                        }[a["action"]]
                    )
                    for a in old
                ]
            mark("previous")
        seen = set()
        x, z, h = [r._measure(list(data), seen) for data in (TRAIN, DEV, qs)]
        y, t = [np.array([PROFILES.index(v) for v in d.values()]) for d in (TRAIN, DEV)]
        mark("replay_features")
        for k, lex in (("flat", False), ("lexical", True)):
            arms[k], config[k] = flat(x, z, h, y, t, lex)
            mark(k)
        info = load(out / "gate.json")["gate"]
        for k, lab in [
            ("replay", y),
            ("shuffled", np.random.default_rng(7601).permutation(y)),
        ]:
            weights = core._learn(*x, lab, info["ridge"], info["lexical_weight"])
            arms[k] = core._decide(*core._read(weights, *h), info["mix"], info["gap"])[
                0
            ].tolist()
            mark(k)
        assert arms["replay"] == arms["temporal"]
    result = dict(messages=qs, report=report, arms=arms, timings=timings, config=config)
    with (out / "predictions.json").open("x") as f:
        json.dump(result, f)


def score(out, key):
    data = load(out / "predictions.json")
    y, group = np.array(load(key)).T
    matched = group < 16
    results = {}
    paired = {}
    arms = data["arms"]
    # Oracle only knows today's response. Assume any immediate override is a one-off.
    arms["today_oracle"] = [int(i % 2 if i < 6 else 8 if i < 9 else i) for i in y]
    for name, arm in arms.items():
        a = np.array(arm)
        right = a == y
        writes = (a >= 4) & (a < 8)
        durable = (y >= 4) & (y < 8)
        tmp = y < 4
        caught = [
            bool(right[(group == i) & np.isin(y, [0, 1, 4, 5])].all())
            for i in range(16)
        ]
        paired[name] = np.array([right[group == i].mean() for i in range(16)])
        results[name] = dict(
            exact=int(right.sum()),
            matched=int(right[matched].sum()),
            both=sum(caught),
            all_four=int(sum(paired[name] == 1)),
            hard=int(right[group == 19].sum()),
            classes=[int(right[matched & (y // 2 == i)].sum()) for i in range(4)],
            durable_hits=int((right & durable).sum()),
            durable_total=int(durable.sum()),
            false_writes=int((writes & ~right).sum()),
            temporary_to_durable=int((writes & tmp).sum()),
            temporary_total=int(tmp.sum()),
            missed_writes=int((durable & ~writes).sum()),
            now=int(sum(PROFILES[i][0] == PROFILES[j][0] for i, j in zip(a, y))),
        )
    ix = np.random.default_rng(7601).integers(16, size=(10000, 16))
    for name, v in paired.items():
        gap = paired["temporal"] - v
        results[name]["paired_difference"] = [
            gap.mean(),
            *np.quantile(gap[ix].mean(1), [0.025, 0.975]),
        ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]), sys.argv[3])
    else:
        _, _, model, backend, output, source, *more = sys.argv
        predict(model, backend, Path(output), source, Path(more[0]) if more else None)
