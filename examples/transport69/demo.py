"""Two support tickets, two policies and an independently checked model read."""

from pathlib import Path
import argparse, importlib.util
from origami import InvariantConsolidator, RelationalTransport


def run(model, backend, save=None):
    spec = importlib.util.spec_from_file_location(
        "support", Path(__file__).resolve().parents[1] / "consolidate68/demo.py"
    )
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    lessons, audit, verify = support.lessons()
    # A starts or continues a service (1 point), B stops it (3 points).
    requests = [audit[0][0][0], audit[1][0][1]]
    print("Tickets", *requests, sep="\n")

    def exercise(receiver):
        adapter = RelationalTransport(receiver)
        print("Transport parameters", adapter.fit()["parameters"])
        results = []
        for op in ("+", "*"):
            query = "Math: {} " + op + " {} = "

            # This independent scoring function is never passed to model inference.
            def correct(labels, answer):
                a, b = [1 if bit == "A" else 3 for bit in labels]
                return answer == str(a + b if op == "+" else a * b)

            report = adapter.check(query, verify=correct)
            print("Checked", query, report["correct"], "of", report["total"])
            decision = adapter.compose(query, requests, require_check=True)
            print(decision["action"], repr(decision["answer"]))
            if decision["action"] != "abstain":
                print(
                    "Recovered symbols",
                    decision["source"]["answers"],
                    "expected A then B",
                )
                print("Relative writes", decision["receiver"]["changes"])
                print(
                    "Correct for these tickets", correct(("A", "B"), decision["answer"])
                )
            results.append(decision)
        return results

    with InvariantConsolidator(model, backend=backend, anchor="pin") as r:
        baseline = r.predict(requests, trace=True)
        accepted = False
        for lesson in lessons:
            log = r.teach(**lesson, verify=verify)
            print("Lesson", log["version"], log["action"])
            accepted |= log["action"] == "learn"
        results = exercise(r)
        if save and accepted:
            r.save_receiver(save)
        while r.version:
            r.rollback()
        if r.predict(requests, trace=True) != baseline:
            raise RuntimeError("Failed restoration")
        print("Base restored")
    if save and accepted:
        with InvariantConsolidator(model, backend=backend, anchor="pin") as r:
            r.load_receiver(save)
            if exercise(r) != results:
                raise RuntimeError("Reload mismatch")
            print("Source and transport replay matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--backend", choices=("hf", "mlx", "auto"), default="auto")
    parser.add_argument("--save")
    run(**vars(parser.parse_args()))
