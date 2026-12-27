"""One small local model, two types of independent check, no downloads."""

import argparse
import json
from origami import Consequence, ConsequenceVerifier
from sqlite_probe import Catalog


def main(model, backend):
    events = ("Noor donated a bicycle to Ted.", "Noor lent a bicycle to Ted.")
    probes = [
        Consequence("use", "Ted can use the bike.", "Ted cannot use the bike."),
        Consequence("keep", "Ted can keep the bike.", "Ted must return the bike."),
    ]

    # A fixture for the example. A real app reads checked facts from its own records.
    def inventory(l, r, q):
        if (l, r) != events:
            return (None, None)
        return {"use": (True, True), "keep": (True, False)}[q.key]

    with ConsequenceVerifier(model, backend=backend) as reader:
        print("Tentative", reader.preview(*events, probes)["proposal"])
        result = reader.verify(*events, probes, inventory, budget=2)
        print(result["status"], result["witness"], result["steps"][-1]["observed"])
        assert result["witness"] == "keep"
        assert reader.replay(json.loads(json.dumps(result)), inventory)
        check = Catalog(dict(perm=[0], thresholds=[[17, 3, 8, 9], [18, 3, 8, 9]]))
        try:
            axis = Consequence(
                "0", "The minimum rating rose.", "The minimum rating stayed the same."
            )
            outcome = reader.discover(
                "Standard eligibility applies.",
                "Buyers must be more satisfied.",
                [axis],
                check,
                budget=5,
            )
            assert reader.replay(outcome, check) and outcome["witness"] == ["0", 17]
            prior = reader.capture_boundaries(
                "Standard eligibility applies.",
                [axis],
                lambda r, q, x: x >= 17,
                budget=6,
            )
            cached = reader.discover(
                "Standard eligibility applies.",
                "Buyers must be more satisfied.",
                [axis],
                check,
                budget=2,
                boundaries=prior,
            )
            assert (
                reader.replay(cached, check) and cached["witness"] == outcome["witness"]
            )
            print(
                "Stored boundary setup",
                prior["spent"],
                "repeat checks",
                cached["spent"],
            )
            print("Probed ratings", [r["point"] for r in outcome["steps"]])
            print("Rating", outcome["witness"][1], "passes only the first rule.")
        finally:
            check.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--backend", choices=("auto", "hf", "mlx"), default="auto")
    main(**vars(p.parse_args()))
