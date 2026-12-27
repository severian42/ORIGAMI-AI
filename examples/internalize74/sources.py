"""Stress calibrated search with genuine conflicts, replicas and broken independence."""

from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from dataclasses import replace
import random, json
from origami import EvidenceSource, EvidenceInquiry


def run(correlated):
    rng = random.Random(74391)
    n = 512
    probs = [0.94, 0.89, 0.81, 0.72, 0.59]
    counts = [sum(rng.random() < p for _ in range(100)) for p in probs]
    truth = [rng.randrange(2) for _ in range(n)]
    outcomes = [[y ^ int(rng.random() > p) for y in truth] for p in probs]
    if correlated:
        shared = [y ^ int(rng.random() > 0.75) for y in truth]
        outcomes = [shared] * 5
    votes = []
    with TemporaryDirectory() as tmp:
        sources = []
        labels = ["pickup", "delivery"]
        for j, k in enumerate([0, 1, 2, 3, 4, 4, 4]):
            path = Path(tmp) / f"s{j}.txt"
            path.write_text(
                "".join(
                    f"Client{i}: Shipping method {labels[v]}. Channel {j}.\n"
                    for i, v in enumerate(outcomes[k])
                )
            )
            sources.append(EvidenceSource(path.stem, path, str(k), counts[k], 100))

        def make(s):
            return EvidenceInquiry(
                s,
                scope="blind",
                topic=["shipping method"],
                choices={l: [l] for l in labels},
            )

        index = make(sources)
        plain = make([replace(s, correct=80) for s in sources])
        for i, y in enumerate(truth):

            def score(d):
                a = None if d.answer is None else int(d.answer == labels[y])
                return [a, d.spent]

            row = {}
            for budget in (3, 7):
                for engine, name in ((index, "weighted"), (plain, "equal")):
                    row[name + str(budget)] = score(
                        engine.investigate(f"Client{i}", budget=budget)
                    )
            # Access-matched majority and single best historical file.
            bits = [v[i] for v in outcomes]
            row["majority3"] = [int((sum(bits[:3]) > 1) == y), 3]
            row["majority7"] = [int((sum(bits) + 2 * bits[4] > 3) == y), 7]
            row["dedup5"] = [int((sum(bits) > 2) == y), 5]
            row["best1"] = [int(bits[counts.index(max(counts))] == y), 1]
            votes.append(row)
    return dict(
        calibration=counts,
        summary={
            name: dict(
                correct=sum(row[name][0] == 1 for row in votes),
                wrong=sum(row[name][0] == 0 for row in votes),
                spent=sum(row[name][1] for row in votes),
            )
            for name in votes[0]
        },
        votes=votes,
    )


if __name__ == "__main__":
    print(json.dumps({k: run(k == "shared") for k in ("independent", "shared")}))
