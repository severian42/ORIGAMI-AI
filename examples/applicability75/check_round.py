"""Score the separate follow-up after all three strategies have finished."""

import sys, json
from pathlib import Path
from followup import NEXT
from lesson import PAIRS, LABELS, KINDS


def read(p):
    return json.loads(p.read_text())


def score(folder, prior):
    ref = Path(prior)
    expected = read(ref / "audit.json")
    metadata = read(ref / "room/manifest.json")
    truth = {
        k: a
        for e, c in zip(expected, metadata)
        for k, a in zip(c["customers"], e["expected"])
    }
    summary = {}
    for arm, r in read(Path(folder) / "followup.json").items():
        correct = wrong = answers = ask = rightplan = preserve = reads = 0
        for row in r["rows"]:
            k = row["subject"]
            profile = NEXT[row["message"]]
            oracle = KINDS[min(PAIRS.index(profile), 4)]
            y = (
                profile[LABELS.index(truth[k])]
                if oracle not in ["investigate", "preserve"]
                else None
            )
            v = row["result"]
            correct += int(v["action"] == oracle and v["answer"] == y)
            reads += len(v["reads"])
            wrong += int(v["answer"] is not None and v["answer"] != y)
            answers += int(v["answer"] is not None)
            ask += int(v["action"] == "investigate")
            preserve += int(v["action"] == "preserve")
            rightplan += int(tuple(v["plan"]["profile"]) == profile)
        summary[arm] = dict(
            rehearsed=len(r["added"]),
            plan=rightplan,
            exact=correct,
            answered=answers,
            wrong=wrong,
            ask=ask,
            preserve=preserve,
            reads=reads,
        )
    return summary


if __name__ == "__main__":
    print(json.dumps(score(*sys.argv[1:]), indent=2))
