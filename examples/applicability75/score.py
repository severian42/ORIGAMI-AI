"""Read frozen prediction files, then and only then open the scoring keys."""

import hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from lesson import LABELS, PAIRS, KINDS
from origami.evolve.applicability75 import _dispatch


def load(p):
    return json.loads(Path(p).read_text())


def route(plan):
    return PAIRS.index(tuple(plan["profile"]))


def summary(y, pred):
    p = np.asarray(pred)
    wrong = (p != y) & ~np.isin(p, [2, 3])
    correct = p == y
    payoff = correct.astype(int) - 3 * wrong
    return dict(
        hits=int(correct.sum()),
        bad=int(wrong.sum()),
        utility=int(payoff.sum()),
        ask=int((p == 2).sum()),
        cells=[
            [
                int(((np.minimum(y, 4) == j) & (np.minimum(p, 4) == k)).sum())
                for k in range(5)
            ]
            for j in range(5)
        ],
        by_group=[int((correct & (np.minimum(y, 4) == i)).sum()) for i in range(5)],
    )


def interval(y, pred, rival):
    rng = np.random.default_rng(7504)
    idx = np.hstack(
        [
            rng.choice(np.flatnonzero(np.minimum(y, 4) == k), size=(10000, 24))
            for k in range(5)
        ]
    )

    def values(p):
        p = np.asarray(p)
        c = (p == y).astype(int)
        return c, c - 3 * ((p != y) & ~np.isin(p, [2, 3]))

    def bootstrap(diff):
        return np.round(
            [diff.mean(), *np.quantile(diff[idx].mean(1), [0.025, 0.975])], 4
        ).tolist()

    return [bootstrap(a - b) for a, b in zip(values(pred), values(rival))]


def measure(folder, panel, prior):
    d = Path(folder)
    panel = Path(panel)
    prior = Path(prior)
    native = load(d / "native.json")
    controls = load(d / "controls.json")["arms"]
    y = np.array(load(panel / "answers.json"))
    qs = load(panel / "requests.json")
    assert len(y) == len(qs) == len(native["plans"]) == 120
    assert native["messages_sha"] == hashlib.sha256(json.dumps(qs).encode()).hexdigest()
    pred = [route(t) for t in native["plans"]]
    assert pred == controls["paired"]["pred"]
    arms = {k: v["pred"] for k, v in controls.items()}
    arms.update(always=[0] * 120, defer=[2] * 120)
    matrix = {k: summary(y, v) for k, v in arms.items()}
    uncertainty = {k: interval(y, pred, v) for k, v in arms.items() if k != "paired"}
    flip = np.array([0, 1, 2, 3, 5, 4])
    swap = np.array([route(t) for t in native["exchanged"]])
    live = {k: Counter() for k in KINDS}
    defaults = Counter()
    previous = {"override": Counter(), "reverse": Counter()}

    def add(stats, result, action, truth):
        stats["n"] += 1
        stats["exact"] += int(result["action"] == action and result["answer"] == truth)
        stats["ask"] += int(result["action"] == "investigate")
        stats["preserve"] += int(result["action"] == "preserve")
        if result["answer"] is not None:
            stats["answered"] += 1
            stats["wrong"] += int(result["answer"] != truth)
            stats["right"] += int(result["answer"] == truth)

    for i, c in enumerate(native["orders"]):
        labels = load(prior / f"grading{i}.json")
        old = [r for r in labels if r[0] in previous]
        assert len(old) == len(c["regression"]) == 32 and len(c["defaults"]) == 16
        for j, a in enumerate(c["defaults"]):
            default = a["answer"]
            actual = labels[j][2]
            defaults["reads"] += len(a["reads"])
            defaults["attempts"] += 1
            defaults["answered"] += int(default is not None)
            defaults["wrong"] += int(default is not None and default != actual)
            for msg, z in zip(native["plans"], y):
                action = KINDS[min(z, 4)]
                truth = PAIRS[z][LABELS.index(actual)] if z not in (2, 3) else None
                add(live[action], _dispatch(msg, default, LABELS), action, truth)
            for pos in [2 * j, 2 * j + 1]:
                tag, k, truth = old[pos]
                assert k == labels[j][1]
                add(
                    previous[tag],
                    _dispatch(c["regression"][pos], default, LABELS),
                    tag,
                    truth,
                )
    unrelated = dict(Counter(t["action"] for t in native["extra"]))
    return dict(
        matrix=matrix,
        uncertainty=uncertainty,
        agreement=int((flip[pred] == swap).sum()),
        swap_hits=int((flip[y] == swap).sum()),
        unrelated=unrelated,
        live=live,
        defaults=defaults,
        previous=previous,
    )


if __name__ == "__main__":
    print(json.dumps(measure(*sys.argv[1:]), indent=2))
