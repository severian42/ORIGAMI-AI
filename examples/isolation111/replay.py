"""Verify the actual Nexus path against the frozen scoring script and old journals."""

import argparse
from pathlib import Path
import numpy as np
from origami.nexus import Nexus, Budget
from origami.nexus.model import file_hash
from data import old, read_bank, load, write, verify_file, MODELS


def check(ok):
    if not ok:
        raise AssertionError("Replay contract violated")


def run(source, fresh, results, out):
    out.mkdir(mode=0o700)
    for name in MODELS:
        _, w, identity = old(source, name)
        ledger = load(source / name / "fit/private.json")
        readers = {}
        truth = {}

        def add(folder, filename):
            verify_file(folder / filename, load(folder / "inputs.lock"))
            reader, meta = read_bank(folder / name / "features.npz")
            check(
                meta["model"] == identity
                and meta["bank"] == file_hash(folder / "bank.json")
            )
            rows = load(folder / filename)
            for g in rows:
                for c in g["cases"]:
                    p = c["prompt"]
                    check(p not in truth)
                    readers[p] = reader
                    truth[p] = c["answer"]
            return rows

        add(source, "training.json")
        reviewed = add(source / "extra", "challenge.json")
        test = add(fresh, "changed.json")

        def build():
            return Nexus(
                lambda p: readers[p](p),
                identity=identity,
                version=ledger["version"],
                verify=lambda p, a: truth[p] == a,
                budget=Budget(**{**ledger["budget"], "reads": 512}),
            )

        learner = build()
        for event in ledger["events"]:
            check(learner.learn(event["rows"]) == event["receipt"])
        np.testing.assert_array_equal(w, learner.weights)
        repair = learner.isolate([dict(g, role="repair") for g in reviewed])
        check(repair["decision"] == "isolate")
        path = out / (name + "-journal.json")
        pin = learner.save(path)
        restored = build().restore(path, sha256=pin)
        check(learner.history == restored.history)
        verify_file(results / (name + ".npz"), load(results / "results.lock"))
        with np.load(results / (name + ".npz"), allow_pickle=False) as raw:
            for key, rows in (("history", reviewed), ("changed", test)):
                prompts = [c["prompt"] for g in rows for c in g["cases"]]
                margins = np.array([restored.decide(p).margin for p in prompts])
                np.testing.assert_allclose(
                    margins, raw["guarded_" + key + "_primary"], atol=1e-8, rtol=0
                )
                np.testing.assert_array_equal(
                    np.sign(margins), np.sign(raw["guarded_" + key + "_primary"])
                )
                np.testing.assert_array_equal(
                    margins, [learner.explain(p)["applied"] for p in prompts]
                )
        audit = restored.qualify(test)
        expected = load(results / "metrics.json")[name]["guarded"]["changed"]["primary"]
        for k, stat in [
            ("losses", "loss"),
            ("fixes", "fix"),
            ("correct", "correct"),
            ("pairs", "pairs"),
        ]:
            check(
                sum(r["candidate"][k] for r in audit["scores"].values())
                == expected[stat]
            )
        check(not audit["passed"])
        blocked = out / (name + "-blocked.json")
        try:
            restored.save(blocked, serving=True)
        except ValueError as exc:
            check("qualification" in str(exc))
        else:
            raise AssertionError("Failed candidate shipped")
        check(not blocked.exists())
        restored.undo()
        check(restored.history == learner.history[:-1])
        write(out / (name + ".json"), dict(qualification=audit, pin=pin, repair=repair))
        print(
            name,
            "all 440 margins reproduced, denied export, restored parent",
            audit["reasons"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "fresh", "results", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
