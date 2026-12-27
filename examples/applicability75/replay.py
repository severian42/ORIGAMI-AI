"""Compare arms on identical frozen measurements. No answers from the test set."""

from pathlib import Path
import sys, time, json
from lesson import TRAIN, DEV, PAIRS, LABELS, TERMS
from compare import evaluate
from origami import EvidenceSkill, ApplicabilityRouter


def run(model, backend, directory, inbox):
    d = Path(directory)
    questions = json.loads((Path(inbox) / "inbox.json").read_text())["messages"]
    with EvidenceSkill(model, backend=backend, labels=LABELS) as m:
        r = ApplicabilityRouter(m, scope="dispatch/v4", terms=TERMS)
        used = set()
        start = time.perf_counter()
        x = r._encode(list(TRAIN), used)
        z = r._encode(list(DEV), used)
        t = r._encode(questions, used)
        split = time.perf_counter()
        result = evaluate(r._swap, x, z, t, questions)
        end = time.perf_counter()
        actual = json.loads((d / "native.json").read_text())
        assert [
            PAIRS.index(tuple(row["profile"])) for row in actual["plans"]
        ] == result["paired"]["pred"]
        with (d / "controls.json").open("x") as out:
            json.dump(
                dict(
                    arms=result, tokens=m.tokens, seconds=split - start, fit=end - split
                ),
                out,
            )


if __name__ == "__main__":
    run(*sys.argv[1:])
