"""A bounded repair review on a real local model. All fixtures are synthetic."""

import argparse, sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from origami import LatentComposer, ConceptGrounder

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators71.demo import teach, PHRASES, TEST, RECORDS, texts


def lesson(op):
    groups = [tuple(texts(name, i) for i in (0, 1)) for name in PHRASES]
    approved = {
        (role, bucket[0], t)
        for role, g in zip(("left", "right", "outcome"), groups)
        for bucket in g
        for t in bucket
    }
    register = {
        (x, z, list(RECORDS.values())[int(i != j)])
        for i, j in product(range(2), repeat=2)
        for a, x in enumerate(groups[0][i])
        for b, z in enumerate(groups[1][j])
        if a != b
    }
    model = ConceptGrounder(op)
    info = model.fit(
        *groups,
        sorted(register),
        equivalent=lambda *p: p in approved,
        verify=lambda *t: t in register,
    )
    print("Verified pairs", info["pairs"], "Training residual", info["loss"])
    return model


def fixture(who):
    # Independent check from the specified customer choice and shipping event.
    labels = (" Alice", " Bob")
    keys = {
        k: f"{who} review — {t}"
        for k, t in zip(labels, ["service matched", "service differed"])
    }
    return [
        (
            f'{who} asked to {PHRASES["requested"][i]}.',
            f'{who} reported the package was {PHRASES["observed"][j]}.',
            keys,
            labels[i != j],
        )
        for i, j in product(range(2), repeat=2)
    ]


def run(path, backend):
    with TemporaryDirectory() as folder, LatentComposer(path, backend=backend) as m:
        op = teach(m, Path(folder))
        m.calibrate()
        model = lesson(op)
        dev, check, old = map(fixture, ["Dana", "Emil", "Sasha"])
        book = {
            (x, z, tuple(opts.items()), expected)
            for rows in (dev, check, old)
            for x, z, opts, expected in rows
        }
        report = model.calibrate(
            dev,
            check,
            old,
            verify=lambda x, z, opts, y: (x, z, tuple(opts.items()), y) in book,
        )
        print("Permission to change answers", report)
        for i, j in product(range(2), repeat=2):
            x, z = TEST[0][i], TEST[1][j]
            args = (x, z, RECORDS)
            before = op.compose(*args)["answer"]
            trace = model.inspect(*args)
            answer = model.decide(*args)
            if model.decide(*args, protect=True)["answer"] != before:
                raise RuntimeError("Protection failed")
            print(
                x,
                z,
                "Expected",
                list(RECORDS)[i != j],
                "Original",
                before,
                "Proposal",
                trace["proposal"],
                "Paths",
                trace["diagnosis"],
                "Final",
                answer["answer"],
                answer["action"],
            )
        model.disable()
        if model.decide(*args)["answer"] != before:
            raise RuntimeError("Rollback failed")
        print("Protected and restored")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--backend", choices=("mlx", "hf"), required=True)
    run(**vars(p.parse_args()))
