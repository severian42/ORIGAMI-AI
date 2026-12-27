"""Same message and event, opposite account histories. Only off-target checks are visible."""

import argparse, sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from origami import ConceptResolver, LatentComposer, ResolutionProbe

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators71.demo import teach, texts, RECORDS, TEST

LEFT = [
    "The control request specifies counter pickup.",
    "The reference order requires collection at the shop.",
]
RIGHT = [
    "Reference shipment collected at the counter.",
    "Archived parcel picked up at the store.",
]
MESSAGE = "Please do it the usual way for my account."


def fit(op, account):
    # The two extra groups are for historical checks only.
    left = [texts("requested", i) for i in range(2)] + [LEFT]
    right = [texts("observed", i) for i in range(2)] + [RIGHT]
    days = [texts("outcome", i) for i in range(2)]
    meaning = [0, 1, 0]
    pairs = {
        (k, g[0], w)
        for k, gs in zip(("left", "right", "outcome"), (left, right, days))
        for g in gs
        for w in g
    }
    links = [
        (left[i][0], right[j][0], days[meaning[i] != meaning[j]][0])
        for i, j in product(range(3), repeat=2)
    ]
    q = ConceptResolver(op, scope=account)
    q.fit(
        left,
        right,
        days,
        links,
        controls=([LEFT[0]], [RIGHT[0]]),
        equivalent=lambda *p: p in pairs,
        verify=lambda *obs: obs in links,
    )
    return q


def demo(path, backend):
    with TemporaryDirectory() as folder, LatentComposer(path, backend=backend) as m:
        m.calibrate()
        op = teach(m, Path(folder))
        for account, previous_pickup_matched in [("shop-v1", True), ("home-v1", False)]:
            resolver = fit(op, account)
            # An archive isolated from the live order. It has no lookup for a current answer.
            saved = {}
            for outcome, positive in zip(
                (texts("outcome", i)[0] for i in (0, 1)), (True, False)
            ):
                saved[ResolutionProbe("left", MESSAGE, RIGHT[0], outcome)] = (
                    previous_pickup_matched == positive
                )
                for i, event in enumerate(TEST[1]):
                    saved[ResolutionProbe("right", LEFT[0], event, outcome)] = (
                        i == 0
                    ) == positive
            for token, desc in RECORDS.items():
                saved[ResolutionProbe("outcome", LEFT[0], RIGHT[0], desc)] = (
                    token == " Alice"
                )

            def check_fact(probe, v):
                return saved.get(probe) is v

            # An independent acceptance fixture runs only after the proposal is frozen.
            policy = {"shop-v1": 0, "home-v1": 1}

            def verify(request, event, roster, key):
                return (
                    request == MESSAGE
                    and key == list(roster)[policy[account] != TEST[1].index(event)]
                )

            def observe(probe):
                print("Ask archive", probe.question)
                return saved.get(probe)

            for i, event in enumerate(TEST[1]):
                data = (MESSAGE, event, RECORDS)
                r = resolver.resolve(
                    *data,
                    observe=observe,
                    budget=1 if i == 0 else 0,
                    verify=verify,
                    confirm_fact=check_fact,
                )
                print(
                    account,
                    event,
                    {
                        k: r[k]
                        for k in (
                            "original",
                            "proposal",
                            "answer",
                            "spent",
                            "reused",
                            "stored",
                            "verified",
                        )
                    },
                )
                if i == 0:
                    filename = Path(folder) / (account + ".json")
                    resolver.save(filename)
                    resolver.clear()
                    resolver.load(filename, confirm_fact=check_fact)
                assert (
                    resolver.resolve(*data, protect=True)["answer"]
                    == op.compose(*data)["answer"]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--backend", choices=("mlx", "hf"), required=True)
    demo(**vars(parser.parse_args()))
