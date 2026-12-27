"""Independently derive scores from raw decisions. Read-only, no model access."""

import json, sys, itertools
from pathlib import Path
import numpy as np


def arithmetic(a, b):
    return [str(a + b), str(a * b)]


def program(values):
    scores = np.asarray(values).reshape(4, 8, 2)

    def digit(j, k, p):
        return 1 if scores[j, k, p] > 0 else 3 if scores[j, k, p] < 0 else None

    records = []
    for j in (1, 2, 3):
        for k in range(8):
            for left, right in itertools.product((0, 1), repeat=2):
                a, b = digit(j - 1, k, left), digit(j, k, right)
                records.append(arithmetic(a, b) if a and b else ["?", "?"])
    return np.array(records)


def replay(root, name):
    def get(key):
        return json.loads((root / (name + "-" + key + ".json")).read_text())

    calibration = get("routes")
    cases = calibration["routes"]
    arms = list(cases["main"])
    dev = "words" not in cases
    oracle = {}
    for category, items in cases.items():
        expected = {
            "main": list("24461339" * 4),
            "late": list("24461339"),
            "three": list("35575779" * 2),
            "words": [
                " red",
                " red",
                " blue",
                " blue",
                " red",
                " blue",
                " red",
                " blue",
            ],
        }[category]
        # The first four main queries are sums. Adjacent prompt groups use product.
        for arm, rec in items.items():
            assert len(expected) == len(rec["answers"])
            hit = np.array(rec["answers"]) == expected
            stats = dict(n=len(hit), right=int(hit.sum()))
            if category in ("main", "late"):
                stats["paired"] = int(hit.reshape(-1, 2, 4).all(1).sum())
            if "single" in rec:
                stats["single_disagreements"] = int(
                    (np.array(rec["single"]) != rec["answers"]).sum()
                )
            oracle.setdefault(category, {})[arm] = stats
    truth = program([1, -1] * 32)
    scores = {k: [] for k in arms + ["execute", "control", "ridge", "frozen"]}
    spending = {k: 0.0 for k in arms + ["source_time", "fit", "audit", "direct_time"]}
    changed = {k: [0, 0] for k in scores}
    loss = old = still = admitted = perfect = 0
    source = [0, 0]
    for family, j, order in itertools.product(
        ("bank", "clinc"), ([0] if dev else range(1, 5)), (1, -1)
    ):
        raw = get(f"{family}{j}-{order}")
        assert raw["group"] == family + str(j) and raw["order"] == order
        assert set(raw["native"]) == set(arms)
        assert len(raw["history"]) == 4
        for rec in raw["history"]:
            if rec["chosen"] is not None:
                admitted += 1
                a = rec["attempts"][rec["chosen"]]
                assert a["lost"] == 0 and a["gain"] > 0 and a["eligible"]
        z = np.asarray(raw["scores"]).reshape(5, 4, 16)
        assert np.isfinite(z).all()
        hit = z * np.tile([1, -1], 8) > 0
        source[0] += int(hit[0].sum())
        source[1] += int(hit[-1].sum())
        clean = True
        for l in range(4):
            ok = hit[l + 1, l]
            clean &= bool(ok.sum() > hit[l, l].sum())
            if l < 3:
                old += int(ok.sum())
                lost = ok & ~hit[l + 2 :, l].all(0)
                clean &= not lost.any()
                loss += int(lost.sum())
                still += int((ok & ~hit[-1, l]).sum())
        perfect += int(clean)
        outputs = dict(
            execute=program(z[-1]),
            control=program(raw["controls"][-1]),
            ridge=program(raw["direct"]),
            frozen=program(z[0]),
        )
        for k, record in raw["native"].items():
            assert len(record["traces"]) == 6
            answers = []
            for sub in record["traces"]:
                assert len(sub["answers"]) == len(sub["ids"]) == 32
                for distances in sub["changes"].values():
                    assert len(distances) == 64 and max(distances) <= (
                        0.250001 if k == "narrow" else 0.500001
                    )
                answers.extend(sub["answers"])
            outputs[k] = np.asarray(answers).reshape(96, 2)
            spending[k] += record["seconds"]
        for k in ("source_time", "fit", "audit", "direct_time"):
            spending[k] += raw[k]
        target = (outputs["internal"] == truth).all(1)
        for k, ans in outputs.items():
            pair = (ans == truth).all(1)
            changed[k][0] += int((target & ~pair).sum())
            changed[k][1] += int((~target & pair).sum())
            scores[k].append(
                [
                    int(pair.sum()),
                    int((ans == truth).sum()),
                    int((ans == outputs["execute"]).all(1).sum()),
                    int(pair.reshape(-1, 4).all(1).sum()),
                ]
            )
    rng = np.random.default_rng(6907)
    g = len(scores["internal"]) // 4
    draws = np.hstack([rng.integers(g, size=(10000, g)) + k * g for k in (0, 1)])

    def mean(rows):
        return np.asarray(rows)[:, 0].reshape(-1, 2).mean(1) / 96

    results = {}
    for k, rows in scores.items():
        delta = mean(scores["internal"]) - mean(rows)
        results[k] = dict(
            totals=np.sum(rows, axis=0).tolist(),
            wins_losses=changed[k],
            gap_points=100 * float(delta.mean()),
            ci_points=np.percentile(delta[draws].mean(1) * 100, [2.5, 97.5]).tolist(),
            groups=mean(rows).tolist(),
        )
    return dict(
        census=oracle,
        spending=spending,
        source=source,
        loss=loss,
        old=old,
        permanent=still,
        perfect=perfect,
        accepted=admitted,
        observations=192 * g * 2,
        results=results,
    )


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    print(
        json.dumps(
            {name: replay(Path(sys.argv[1]), name) for name in ("qwen", "smol")},
            indent=2,
            allow_nan=False,
        )
    )
